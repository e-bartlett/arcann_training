"""
#----------------------------------------------------------------------------------------------------#
#   ArcaNN: Automatic training of Reactive Chemical Architecture with Neural Networks                #
#   Copyright 2022-2024 ArcaNN developers group <https://github.com/arcann-chem>                     #
#                                                                                                    #
#   SPDX-License-Identifier: AGPL-3.0-only                                                           #
#----------------------------------------------------------------------------------------------------#
Created: 2022/01/01
Last modified: 2024/07/14
"""

# Standard library modules
import logging
import sys
from pathlib import Path
from copy import deepcopy
import random
import re
import subprocess

# Non-standard library imports
import numpy as np
import yaml

# Local imports
from arcann_training.common.check import validate_step_folder
from arcann_training.common.filesystem import check_directory
from arcann_training.common.json import (
    backup_and_overwrite_json_file,
    get_key_in_dict,
    load_default_json_file,
    load_json_file,
    write_json_file,
    replace_values_by_key_name,
)
from arcann_training.common.list import (
    replace_substring_in_string_list,
    string_list_to_textfile,
    textfile_to_string_list,
    python_to_string_list,
)
from arcann_training.common.machine import (
    get_machine_keyword,
    get_machine_spec_for_step,
)
from arcann_training.common.slurm import replace_in_slurm_file_general
from arcann_training.common.xyz import is_isolated_atom_frame, iter_xyz_frames_raw
from arcann_training.training.utils import (
    calculate_decay_rate,
    calculate_decay_steps,
    check_initial_datasets,
    validate_deepmd_config,
    generate_training_json,
)


def _concatenate_init_xyz(src_paths, dest, arcann_logger):
    """Concatenate extended XYZ files into ``dest`` for MACE.

    Each initial dataset may carry its own IsolatedAtom (E0) frames; only the
    first one per element is kept, with a warning if a later one differs.
    """
    seen_isolated = {}
    with dest.open("w") as out:
        for src_path in src_paths:
            for comment, atom_lines in iter_xyz_frames_raw(src_path):
                if is_isolated_atom_frame(comment):
                    element = atom_lines[0].split()[0]
                    if element in seen_isolated:
                        if seen_isolated[element] != (comment, atom_lines):
                            arcann_logger.warning(
                                f"IsolatedAtom frame for {element} in {src_path} "
                                f"differs from an earlier one; keeping the first."
                            )
                        continue
                    seen_isolated[element] = (comment, atom_lines)
                out.write(f"{len(atom_lines)}\n{comment}")
                out.writelines(atom_lines)
    arcann_logger.info(
        f"Built {dest} from: {', '.join(str(path) for path in src_paths)}."
    )


# input.json key -> (mace_train.yaml key, fallback if the yaml doesn't set it).
# Keep erb_user_files/mace_default_input.json in sync with the fallbacks.
MACE_YAML_INPUT_KEYS = {
    "mace_max_num_epochs": ("max_num_epochs", 500),
    "mace_batch_size": ("batch_size", 10),
    "mace_valid_batch_size": ("valid_batch_size", 10),
}

# hydrated_electron_mode: size of the centroid-model committee
# (input.json key centroid_nb_models).
CENTROID_NB_MODELS_DEFAULT = 3


def _set_yaml_keys(lines, values):
    """Set top-level ``key: value`` lines in a yaml text, keeping comments.

    Every existing line for a key is rewritten (so duplicates can't disagree);
    keys not present are appended.
    """
    lines = list(lines)
    for key, value in values.items():
        pattern = re.compile(rf"^{re.escape(key)}\s*:")
        found = False
        for i, line in enumerate(lines):
            if pattern.match(line):
                lines[i] = f"{key}: {value}"
                found = True
        if not found:
            lines.append(f"{key}: {value}")
    return lines


def _prepare_mace(
    arcann_logger,
    current_path,
    training_path,
    control_path,
    padded_curr_iter,
    curr_iter,
    default_input_json,
    user_input_json,
    current_input_json,
    main_json,
    previous_training_json,
    machine,
    machine_spec,
    machine_walltime_format,
):
    """MACE branch of ``training prepare`` (see ``main``'s early return).

    Shares ``main``'s preamble (iteration number, JSON loads, machine spec,
    the labeling-extracted gate). Everything ``main`` does after that point
    is DeePMD-only -- dptrain version discovery, the exp-LR recompute, the
    per-NNP ``training.json`` -- so this function replaces it wholesale:

    * ``training_json`` via the shared merge, then ``deepmd_model_version``
      forced to ``"mace"`` and compression marked done (n/a for MACE).
    * ``<iter>-training/{train,valid}.xyz`` (if not already there) are
      the concatenation of ``data/init_*/{train,val}.xyz`` and of the
      labeled sets ``labeling extract`` wrote for iterations 1..<iter>
      (``data/<sys>_<NNN>/{train,val}.xyz``, electron as the ``X`` atom at
      the spin-density centroid in ``hydrated_electron_mode``). They are
      copied into each NNP directory, and, when ``hydrated_electron_mode``
      is on, into ``<iter>-training/centroid/`` (unless a centroid set is
      already there).
    * per NNP: ``mace_train.yaml`` (from ``user_files/mace_train.yaml``
      with ``_R_SEED_`` filled and the ``MACE_YAML_INPUT_KEYS`` settings
      -- ``mace_max_num_epochs``, ``mace_batch_size``,
      ``mace_valid_batch_size`` in input.json -- applied) and
      ``job_mace_train_<arch>_<machine>.sh``.
    """
    user_files_path = training_path / "user_files"

    # Opt-in, off by default: whether a companion centroid (electron-
    # position) model is also staged alongside the force model.
    hydrated_electron_mode = main_json.get("hydrated_electron_mode", False)

    # generate_training_json type-checks deepmd_model_version against the
    # numeric default, so drop any string value before the merge (also the
    # previous iteration's "mace"), then mark.
    current_input_json.pop("deepmd_model_version", None)
    training_json, current_input_json = generate_training_json(
        current_input_json,
        {k: v for k, v in previous_training_json.items() if k != "deepmd_model_version"},
        default_input_json,
    )
    training_json["deepmd_model_version"] = "mace"
    current_input_json["deepmd_model_version"] = "mace"
    arcann_logger.info(f"Engine: MACE.")

    # MACE run_train config template.
    mace_config_path = user_files_path / "mace_train.yaml"
    if not mace_config_path.is_file():
        arcann_logger.error(f"No mace_train.yaml in {user_files_path}. Aborting...")
        return 1
    mace_config_template = textfile_to_string_list(mace_config_path)

    # Job file for this machine.
    job_file_name = f"job_mace_train_{machine_spec['arch_type']}_{machine}.sh"
    if not (user_files_path / job_file_name).is_file():
        arcann_logger.error(f"No {job_file_name} in {user_files_path}. Aborting...")
        return 1
    master_job_file = textfile_to_string_list(user_files_path / job_file_name)

    current_input_json["job_email"] = get_key_in_dict(
        "job_email", user_input_json, previous_training_json, default_input_json
    )

    # --- force-model training set -----------------------------------------
    # train.xyz / valid.xyz are built, unless already present in this
    # iteration's <iter>-training/ (a hand-made set takes precedence), by
    # concatenating {train,val}.xyz of every initial dataset (data/init_*,
    # with use_initial_datasets) and of every labeled set written by the MACE
    # 'labeling extract' up to this iteration (data/<sys>_<NNN>/ and
    # data/<sys>-disturbed_<NNN>/, NNN = 001..<iter>).
    train_xyz = current_path / "train.xyz"
    valid_xyz = current_path / "valid.xyz"
    dataset_paths = []
    if training_json["use_initial_datasets"]:
        init_dataset_paths = [
            training_path / "data" / name for name in main_json["initial_datasets"]
        ]
        missing = [
            str(path / src_name)
            for path in init_dataset_paths
            for src_name in ("train.xyz", "val.xyz")
            if not (path / src_name).is_file()
        ]
        if missing and not (train_xyz.is_file() and valid_xyz.is_file()):
            arcann_logger.error(f"Not found: {', '.join(missing)}. Aborting...")
            return 1
        dataset_paths += init_dataset_paths
    for iteration in range(1, curr_iter + 1):
        padded_iteration = str(iteration).zfill(3)
        for system_auto in main_json["systems_auto"]:
            for name in (system_auto, f"{system_auto}-disturbed"):
                labeled_path = training_path / "data" / f"{name}_{padded_iteration}"
                if (labeled_path / "train.xyz").is_file():
                    dataset_paths.append(labeled_path)
    for src_name, dest in (("train.xyz", train_xyz), ("val.xyz", valid_xyz)):
        if dest.is_file():
            arcann_logger.info(f"Using the existing {dest}.")
            continue
        src_paths = [
            path / src_name for path in dataset_paths if (path / src_name).is_file()
        ]
        if src_paths:
            _concatenate_init_xyz(src_paths, dest, arcann_logger)
    if not train_xyz.is_file() or not valid_xyz.is_file():
        arcann_logger.error(
            f"{train_xyz} and {valid_xyz} could not be built (no initial "
            f"datasets and no data/<sys>_<iter>/ from 'labeling extract'), "
            f"and were not provided. Aborting..."
        )
        return 1

    # --- user-settable mace_train.yaml keys --------------------------------
    # Priority: input.json > previous iteration > value in mace_train.yaml >
    # fallback below. The resolved value is written into each NNP's yaml and
    # recorded in used_input.json / training_<iter>.json.
    try:
        mace_config_yaml = yaml.safe_load("\n".join(mace_config_template)) or {}
    except yaml.YAMLError:
        # e.g. an unquoted _R_ slot the parser chokes on; fall back to fallbacks.
        mace_config_yaml = {}
    mace_yaml_overrides = {}
    for input_key, (yaml_key, fallback) in MACE_YAML_INPUT_KEYS.items():
        if user_input_json.get(input_key) not in (None, "default"):
            value = user_input_json[input_key]
        elif input_key in previous_training_json:
            value = previous_training_json[input_key]
        elif isinstance(mace_config_yaml.get(yaml_key), int):
            value = mace_config_yaml[yaml_key]
        else:
            value = fallback
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            arcann_logger.error(
                f"'{input_key}' must be a positive integer (got {value!r}). Aborting..."
            )
            return 1
        mace_yaml_overrides[yaml_key] = value
        training_json[input_key] = value
        current_input_json[input_key] = value
        arcann_logger.info(f"MACE {yaml_key}: {value}")
    mace_config_template = _set_yaml_keys(mace_config_template, mace_yaml_overrides)

    # --- epochs + walltime (P2 tunes these) -------------------------------
    mace_s_per_epoch = 150.0  # ~1.5x the L40 figure in gpu_survey_summary.md
    max_epochs = mace_yaml_overrides["max_num_epochs"]
    if user_input_json.get("mean_s_per_step", 0) > 1:
        mace_s_per_epoch = user_input_json["mean_s_per_step"]
    walltime_approx_s = int(np.ceil(max_epochs * mace_s_per_epoch * 1.3 / 3600) * 3600)

    for target in (training_json, current_input_json):
        target["numb_steps"] = max_epochs
        target["mean_s_per_step"] = mace_s_per_epoch
        target["job_walltime_train_h"] = float(walltime_approx_s / 3600)

    training_json = {
        **training_json,
        "is_prepared": True,
        "is_launched": False,
        "is_checked": False,
        "is_centroid_launched": False,
        "is_centroid_checked": False,
        "is_freeze_launched": False,
        "is_frozen": False,
        "is_compress_launched": True,  # compression is n/a for MACE
        "is_compressed": True,
        "is_incremented": False,
    }

    # --- per-NNP: yaml + job + copy the xyz ------------------------------
    for nnp in range(1, main_json["nnp_count"] + 1):
        local_path = current_path / f"{nnp}"
        local_path.mkdir(exist_ok=True)
        check_directory(local_path)

        random.seed()
        seed = int(f"{nnp}{random.randrange(0, 1000)}{padded_curr_iter}")

        mace_config = replace_substring_in_string_list(
            mace_config_template, "_R_SEED_", str(seed)
        )
        string_list_to_textfile(
            local_path / "mace_train.yaml", mace_config, read_only=True
        )

        job_file = replace_in_slurm_file_general(
            master_job_file,
            machine_spec,
            walltime_approx_s,
            machine_walltime_format,
            current_input_json["job_email"],
        )
        job_file = replace_substring_in_string_list(
            job_file, "_R_MACE_CONFIG_", "mace_train.yaml"
        )
        job_file = replace_substring_in_string_list(
            job_file, "_R_MACE_NAME_", f"mace_{nnp}_{padded_curr_iter}"
        )
        job_file = replace_substring_in_string_list(
            job_file, "_R_MACE_LOG_", "training.log"
        )
        job_file = replace_substring_in_string_list(job_file, "_R_SEED_", str(seed))
        string_list_to_textfile(
            local_path / f"job_mace_train_{machine_spec['arch_type']}_{machine}.sh",
            job_file,
            read_only=True,
        )

        for xyz in ("train.xyz", "valid.xyz"):
            subprocess.run(
                ["rsync", "-a", str(current_path / xyz), str(local_path / xyz)]
            )

    # --- centroid (electron-position) model: part of hydrated_electron_mode
    # This project also trains a companion "centroid" model that regresses
    # the electron's centroid position, sharing the same growing label set.
    # <iter>-training/centroid/{train,valid}.xyz are copied from the force
    # set above (<iter>-training/{train,valid}.xyz) unless already present,
    # so a centroid set prepared outside of ArcaNN takes precedence; this
    # step then stages the centroid training job.
    if hydrated_electron_mode:
        centroid_job_name = f"job_mace_centroid_{machine_spec['arch_type']}_{machine}.sh"
        if not (user_files_path / centroid_job_name).is_file():
            arcann_logger.error(f"No {centroid_job_name} in {user_files_path}. Aborting...")
            return 1

        # Committee of centroid models: centroid_nb_models members, each in
        # centroid/<m>/ with its own seed, trained to NNP/centroid_<m>_<iter>.model.
        # Priority: input.json > previous iteration > CENTROID_NB_MODELS_DEFAULT.
        # Member 1 is also published as NNP/centroid_<iter>.model, the model
        # exploration propagates with and compare_centroid_models.py scores.
        if user_input_json.get("centroid_nb_models") not in (None, "default"):
            centroid_nb_models = user_input_json["centroid_nb_models"]
        else:
            centroid_nb_models = previous_training_json.get(
                "centroid_nb_models", CENTROID_NB_MODELS_DEFAULT
            )
        if (
            isinstance(centroid_nb_models, bool)
            or not isinstance(centroid_nb_models, int)
            or centroid_nb_models < 1
        ):
            arcann_logger.error(
                f"'centroid_nb_models' must be a positive integer "
                f"(got {centroid_nb_models!r}). Aborting..."
            )
            return 1
        training_json["centroid_nb_models"] = centroid_nb_models
        current_input_json["centroid_nb_models"] = centroid_nb_models
        arcann_logger.info(f"MACE Centroid committee: {centroid_nb_models} model(s).")

        centroid_dir = current_path / "centroid"
        centroid_dir.mkdir(exist_ok=True)
        (training_path / "NNP").mkdir(parents=True, exist_ok=True)

        for xyz in ("train.xyz", "valid.xyz"):
            if not (centroid_dir / xyz).is_file():
                subprocess.run(
                    ["rsync", "-a", str(current_path / xyz), str(centroid_dir / xyz)]
                )
                arcann_logger.info(f"Copied {current_path / xyz} to {centroid_dir / xyz}.")

        if not (centroid_dir / "train.xyz").is_file():
            arcann_logger.error(
                f"{centroid_dir / 'train.xyz'} must already exist (prepared "
                f"outside of ArcaNN's automation). Aborting..."
            )
            return 1

        # A single-model job staged in centroid/ by an earlier prepare would
        # otherwise be mistaken for a member.
        stale_job = centroid_dir / centroid_job_name
        if stale_job.is_file():
            stale_job.unlink()
            arcann_logger.info(f"Removed the single-model {stale_job}.")

        centroid_job_template = textfile_to_string_list(user_files_path / centroid_job_name)
        if not any("_R_CENTROID_SEED_" in line for line in centroid_job_template):
            arcann_logger.error(
                f"{centroid_job_name} has no _R_CENTROID_SEED_: every committee "
                f"member would train with the same seed. Aborting..."
            )
            return 1
        nnp_dir = (training_path / "NNP").resolve()
        padded_prev_iter = str(curr_iter - 1).zfill(3)
        for member in range(1, centroid_nb_models + 1):
            member_dir = centroid_dir / f"{member}"
            member_dir.mkdir(exist_ok=True)
            for xyz in ("train.xyz", "valid.xyz"):
                subprocess.run(
                    ["rsync", "-a", str(centroid_dir / xyz), str(member_dir / xyz)]
                )

            random.seed()
            seed = int(f"{member}{random.randrange(0, 1000)}{padded_curr_iter}")

            # Warm-start each member from its own predecessor; with none (the
            # first committee iteration, or iteration 0) it cold-starts.
            centroid_init_from = ""
            if curr_iter > 0:
                prev_member = nnp_dir / f"centroid_{member}_{padded_prev_iter}.model"
                if prev_member.is_file():
                    centroid_init_from = str(prev_member)
            arcann_logger.info(
                f"MACE Centroid {member}: seed {seed}, "
                + (f"warm start from {centroid_init_from}." if centroid_init_from else "cold start.")
            )

            centroid_job = replace_in_slurm_file_general(
                centroid_job_template,
                machine_spec,
                walltime_approx_s,
                machine_walltime_format,
                current_input_json["job_email"],
            )
            for key, value in (
                ("_R_CENTROID_NAME_", f"centroid_{member}_{padded_curr_iter}"),
                # member 1 is also published under the single-model name
                ("_R_CENTROID_ALIAS_", f"centroid_{padded_curr_iter}" if member == 1 else ""),
                ("_R_CENTROID_SEED_", str(seed)),
                ("_R_CENTROID_INIT_FROM_", centroid_init_from),
                ("_R_CENTROID_NNP_DIR_", str(nnp_dir)),
            ):
                centroid_job = replace_substring_in_string_list(centroid_job, key, value)
            string_list_to_textfile(
                member_dir / centroid_job_name, centroid_job, read_only=True
            )

        # Centroid model comparison (every NNP/centroid_<k>.model on every
        # data/<sys>_<j> labelled set, with a figure). The script is copied
        # here; `training freeze` stages job_mace_centroid_compare_* from
        # user_files/ with the freeze machine spec and launches it, once this
        # iteration's centroid model is in NNP/.
        compare_script = user_files_path / "compare_centroid_models.py"
        if compare_script.is_file():
            string_list_to_textfile(
                current_path / compare_script.name,
                python_to_string_list(compare_script),
                read_only=True,
            )
            arcann_logger.info(f"Copied {compare_script.name} to {current_path}.")
        else:
            arcann_logger.warning(
                f"No {compare_script.name} in {user_files_path}: the centroid "
                f"model comparison will not run at freeze."
            )
        del compare_script

    write_json_file(main_json, (control_path / "config.json"), read_only=True)
    write_json_file(
        training_json,
        (control_path / f"training_{padded_curr_iter}.json"),
        read_only=True,
    )
    backup_and_overwrite_json_file(
        current_input_json, (current_path / "used_input.json"), read_only=True
    )

    arcann_logger.info(f"-" * 88)
    arcann_logger.info(f"Step: Training - Phase: Prepare is a success!")
    return 0


def main(
    current_step: str,
    current_phase: str,
    deepmd_iterative_path: Path,
    fake_machine=None,
    user_input_json_filename: str = "input.json",
):
    # Get the logger
    arcann_logger = logging.getLogger("ArcaNN")

    # Get the current path and set the training path as the parent of the current path
    current_path = Path(".").resolve()
    training_path = current_path.parent

    # Log the step and phase of the program
    arcann_logger.info(
        f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()}."
    )
    arcann_logger.debug(f"Current path :{current_path}")
    arcann_logger.debug(f"Training path: {training_path}")
    arcann_logger.debug(f"Program path: {deepmd_iterative_path}")
    arcann_logger.info(f"-" * 88)

    # Check if the current folder is correct for the current step
    validate_step_folder(current_step)

    # Get the current iteration number
    padded_curr_iter = Path().resolve().parts[-1].split("-")[0]
    curr_iter = int(padded_curr_iter)
    arcann_logger.debug(f"curr_iter, padded_curr_iter: {curr_iter}, {padded_curr_iter}")

    # Load the default input JSON
    default_input_json = load_default_json_file(
        deepmd_iterative_path / "assets" / "default_config.json"
    )[current_step]
    default_input_json_present = bool(default_input_json)
    if (
        default_input_json_present
        and not (current_path / "default_input.json").is_file()
    ):
        write_json_file(
            default_input_json, (current_path / "default_input.json"), read_only=True
        )
    arcann_logger.debug(f"default_input_json: {default_input_json}")
    arcann_logger.debug(f"default_input_json_present: {default_input_json_present}")

    # Load the user input JSON
    if (current_path / user_input_json_filename).is_file():
        user_input_json = load_json_file((current_path / user_input_json_filename))
    else:
        user_input_json = {}
    user_input_json_present = bool(user_input_json)
    arcann_logger.debug(f"user_input_json: {user_input_json}")
    arcann_logger.debug(f"user_input_json_present: {user_input_json_present}")

    #EB copy over code
    analysis_code_1 = python_to_string_list(
                training_path / "user_files" / "plot_loss.py"
            )
    analysis_1 = deepcopy(analysis_code_1)
    string_list_to_textfile(
                current_path
                / "plot_loss.py",
                analysis_1,
                read_only=True,
            )

    # Make a deepcopy of it to create the used input JSON
    current_input_json = deepcopy(user_input_json)

    # Get control path and load the main JSON
    control_path = training_path / "control"
    main_json = load_json_file((control_path / "config.json"))

    # Load the previous training JSON
    if curr_iter > 0:
        prev_iter = curr_iter - 1
        padded_prev_iter = str(prev_iter).zfill(3)
        previous_training_json = load_json_file(
            (control_path / f"training_{padded_prev_iter}.json")
        )
        del prev_iter, padded_prev_iter
    else:
        previous_training_json = {}

    # Get the machine keyword (Priority: user > previous > default)
    # And update the merged input JSON
    user_machine_keyword = get_machine_keyword(
        current_input_json, previous_training_json, default_input_json, "train"
    )
    # Set it to None if bool, because: get_machine_spec_for_step needs None
    user_machine_keyword = (
        None if isinstance(user_machine_keyword, bool) else user_machine_keyword
    )
    arcann_logger.debug(f"user_machine_keyword: {user_machine_keyword}")

    # From the keyword (or default), get the machine spec (or for the fake one)
    (
        machine,
        machine_walltime_format,
        machine_job_scheduler,
        machine_launch_command,
        machine_max_jobs,
        machine_max_array_size,
        user_machine_keyword,
        machine_spec,
    ) = get_machine_spec_for_step(
        deepmd_iterative_path,
        training_path,
        "training",
        fake_machine,
        user_machine_keyword,
    )
    arcann_logger.debug(f"machine: {machine}")
    arcann_logger.debug(f"machine_walltime_format: {machine_walltime_format}")
    arcann_logger.debug(f"machine_job_scheduler: {machine_job_scheduler}")
    arcann_logger.debug(f"machine_launch_command: {machine_launch_command}")
    arcann_logger.debug(f"machine_max_jobs: {machine_max_jobs}")
    arcann_logger.debug(f"machine_max_array_size: {machine_max_array_size}")
    arcann_logger.debug(f"user_machine_keyword: {user_machine_keyword}")
    arcann_logger.debug(f"machine_spec: {machine_spec}")

    current_input_json["user_machine_keyword_train"] = user_machine_keyword
    arcann_logger.debug(f"current_input_json: {current_input_json}")

    if fake_machine is not None:
        arcann_logger.info(f"Pretending to be on: '{fake_machine}'.")
    else:
        arcann_logger.info(f"Machine identified: '{machine}'.")
    del fake_machine

    # Check if we can continue
    if curr_iter > 0:
        labeling_json = load_json_file(
            (control_path / f"labeling_{padded_curr_iter}.json")
        )
        if not labeling_json["is_extracted"]:
            arcann_logger.error(f"Lock found. Please execute 'labeling extract' first.")
            arcann_logger.error(f"Aborting...")
            return 1
        # exploration_json = load_json_file((control_path / f"exploration_{padded_curr_iter}.json"))
    else:
        # exploration_json = {}
        labeling_json = {}

    # MACE engine: everything below here is DeePMD-only. Hand off to the
    # self-contained MACE branch (shares the preamble above).
    if main_json.get("mlip_engine", "deepmd") == "mace":
        return _prepare_mace(
            arcann_logger,
            current_path,
            training_path,
            control_path,
            padded_curr_iter,
            curr_iter,
            default_input_json,
            user_input_json,
            current_input_json,
            main_json,
            previous_training_json,
            machine,
            machine_spec,
            machine_walltime_format,
        )

    if "deepmd_model_version" not in user_input_json:
        dptrain_list = []
        for file in (current_path.parent / "user_files").iterdir():
            if file.suffix != ".json":
                continue
            if "dptrain" not in file.stem:
                continue
            dptrain_list.append(file)
        arcann_logger.debug(f"dptrain_list: {dptrain_list}")
        del file

        if not dptrain_list:
            arcann_logger.error(
                f"No dptrain_DEEPMDVERSION.json files found in {(current_path.parent / 'user_files')}"
            )
            arcann_logger.error(f"Aborting...")
            return 1

        dptrain_max_version = 0
        for dptrain in dptrain_list:
            dptrain_max_version = max(
                dptrain_max_version, float(dptrain.stem.split("_")[-1])
            )
        del dptrain

        arcann_logger.debug(f"dptrain_max_version: {dptrain_max_version}")
        current_input_json["deepmd_model_version"] = dptrain_max_version
        del dptrain_list, dptrain_max_version

    # Generate/update both the training JSON and the merged input JSON
    # Priority: user/current > previous > default
    training_json, current_input_json = generate_training_json(
        current_input_json, previous_training_json, default_input_json
    )
    arcann_logger.info(
        f"Using DeePMD version: {current_input_json['deepmd_model_version']}"
    )
    arcann_logger.debug(f"training_json: {training_json}")
    arcann_logger.debug(f"current_input_json: {current_input_json}")

    # Check if the job file exists
    job_file_name = f"job_deepmd_train_{machine_spec['arch_type']}_{machine}.sh"
    if (current_path.parent / "user_files" / job_file_name).is_file():
        master_job_file = textfile_to_string_list(
            current_path.parent / "user_files" / job_file_name
        )
    else:
        arcann_logger.error(
            f"No JOB file provided for '{current_step.capitalize()} / {current_phase.capitalize()}' for this machine."
        )
        arcann_logger.error(f"Aborting...")
        return 1

    arcann_logger.debug(
        f"master_job_file: {master_job_file[0:5]}, {master_job_file[-5:-1]}"
    )
    current_input_json["job_email"] = get_key_in_dict(
        "job_email", user_input_json, previous_training_json, default_input_json
    )
    del job_file_name

    # Check DeePMD version
    validate_deepmd_config(training_json)

    # Check if the default input json file exists
    dp_train_input_path = (
        training_path
        / "user_files"
        / f"dptrain_{training_json['deepmd_model_version']}.json"
    ).resolve()

    dp_train_input = load_json_file(dp_train_input_path)
    if "type_map" not in main_json:
        type_map = []
        for element in main_json["properties"]:
            type_map.append(main_json["properties"][element]["symbol"])
        main_json["type_map"] = type_map

    # Make sure they are the same
    if dp_train_input["model"]["type_map"] != main_json["type_map"]:
        arcann_logger.error(
            f"Type map in {dp_train_input_path} does not match the one in config.json."
        )
        arcann_logger.error(f"Aborting...")
        return 1

    # main_json["type_map"] = {}
    # main_json["type_map"] = dp_train_input["model"]["type_map"]
    del dp_train_input_path
    arcann_logger.debug(f"dp_train_input: {dp_train_input}")
    arcann_logger.debug(f"main_json: {main_json}")

    # Check the initial sets json file
    initial_datasets_info = check_initial_datasets(training_path)
    arcann_logger.debug(f"initial_datasets_info: {initial_datasets_info}")

    # Let us find what is in data
    data_path = training_path / "data"
    check_directory(data_path)

    # This is building the datasets (roughly 200 lines)
    # TODO later
    systems = []
    extra_datasets = []
    validation_datasets = []
    for data_dir in data_path.iterdir():
        if data_dir.is_dir():
            # Escape initial/extra sets, because initial get added first and extra as last, and also escape init_
            # not in initial_json (in case of removal)
            if (
                data_dir.name not in initial_datasets_info.keys()
                and "extra_" != data_dir.name[:6]
                and "init_" != data_dir.name[:5]
            ):
                # Escape test sets
                if "test_" != data_dir.name[:5]:
                    # Escape if set iter is superior as iter, it is only for reprocessing old stuff
                    try:
                        if int(data_dir.name.rsplit("_", 1)[-1]) <= curr_iter:
                            systems.append(data_dir.name.rsplit("_", 1)[0])
                    # TODO Better except clause
                    except:
                        pass
                else:
                    validation_datasets.append(data_dir.name)
            # Get the extra sets !
            elif "extra_" == data_dir.name[:6]:
                extra_datasets.append(data_dir.name)
    del data_dir

    # TODO Implement validation dataset
    del validation_datasets

    # Training sets list construction
    dp_train_input_datasets = []
    training_datasets = []

    # Initial
    initial_count = 0
    if training_json["use_initial_datasets"]:
        for it_datasets_initial_json in initial_datasets_info.keys():
            if (data_path / it_datasets_initial_json).is_dir():
                dp_train_input_datasets.append(
                    f"{(Path(data_path.parts[-1]) / it_datasets_initial_json / '_')}"[
                        :-1
                    ]
                )
                training_datasets.append(it_datasets_initial_json)
                initial_count += initial_datasets_info[it_datasets_initial_json]

        del it_datasets_initial_json
    del initial_datasets_info

    # This trick remove duplicates from list via set
    systems = list(set(systems))
    systems = [i for i in systems if i not in main_json["systems_auto"]]
    systems = [
        i
        for i in systems
        if i not in [zzz + "-disturbed" for zzz in main_json["systems_auto"]]
    ]
    systems = sorted(systems)
    main_json["systems_adhoc"] = systems
    del systems

    # TODO As function
    # Automatic Systems (aka systems_auto in the initialization first) && all the others are not automated !
    # Total and what is added just for this iteration
    added_auto_count = 0
    added_adhoc_count = 0
    added_auto_iter_count = 0
    added_adhoc_iter_count = 0

    if curr_iter > 0:
        for iteration in np.arange(1, curr_iter + 1):
            padded_iteration = str(iteration).zfill(3)
            try:
                for system_auto in main_json["systems_auto"]:
                    if (data_path / f"{system_auto}_{padded_iteration}").is_dir():
                        dp_train_input_datasets.append(
                            f"{(Path(data_path.parts[-1]) / (system_auto+'_'+padded_iteration) / '_')}"[
                                :-1
                            ]
                        )
                        training_datasets.append(f"{system_auto}_{padded_iteration}")
                        added_auto_count += np.load(
                            data_path
                            / f"{system_auto}_{padded_iteration}"
                            / "set.000"
                            / "box.npy"
                        ).shape[0]
                        if iteration == curr_iter:
                            added_auto_iter_count += np.load(
                                data_path
                                / f"{system_auto}_{padded_iteration}"
                                / "set.000"
                                / "box.npy"
                            ).shape[0]
                del system_auto
            except (KeyError, NameError):
                pass
            try:
                for system_auto_disturbed in [
                    zzz + "-disturbed" for zzz in main_json["systems_auto"]
                ]:
                    if (
                        data_path / f"{system_auto_disturbed}_{padded_iteration}"
                    ).is_dir():
                        dp_train_input_datasets.append(
                            f"{(Path(data_path.parts[-1]) / (system_auto_disturbed+'_'+padded_iteration) / '_')}"[
                                :-1
                            ]
                        )
                        training_datasets.append(
                            f"{system_auto_disturbed}_{padded_iteration}"
                        )
                        added_auto_count += np.load(
                            data_path
                            / f"{system_auto_disturbed}_{padded_iteration}"
                            / "set.000"
                            / "box.npy"
                        ).shape[0]
                        if iteration == curr_iter:
                            added_auto_iter_count += np.load(
                                data_path
                                / f"{system_auto_disturbed}_{padded_iteration}"
                                / "set.000"
                                / "box.npy"
                            ).shape[0]
                del system_auto_disturbed
            except (KeyError, NameError):
                pass
            try:
                for system_adhoc in main_json["systems_adhoc"]:
                    if (data_path / f"{system_adhoc}_{padded_iteration}").is_dir():
                        dp_train_input_datasets.append(
                            f"{(Path(data_path.parts[-1]) / (system_adhoc+'_'+padded_iteration) / '_')}"[
                                :-1
                            ]
                        )
                        training_datasets.append(f"{system_adhoc}_{padded_iteration}")
                        added_auto_count = (
                            added_auto_count
                            + np.load(
                                data_path
                                / f"{system_adhoc}_{padded_iteration}"
                                / "set.000"
                                / "box.npy"
                            ).shape[0]
                        )
                        if iteration == curr_iter:
                            added_auto_iter_count += np.load(
                                data_path
                                / f"{system_adhoc}_{padded_iteration}"
                                / "set.000"
                                / "box.npy"
                            ).shape[0]
                del system_adhoc
            except (KeyError, NameError):
                pass
        del iteration, padded_iteration
    # TODO End of As function

    # Finally the extra sets !
    extra_count = 0
    if training_json["use_extra_datasets"]:
        main_json["extra_datasets"] = extra_datasets
        del extra_datasets
        for extra_dataset in main_json["extra_datasets"]:
            dp_train_input_datasets.append(
                f"{(Path(data_path.parts[-1]) / extra_dataset / '_')}"[:-1]
            )
            training_datasets.append(extra_dataset)
            extra_count += np.load(
                data_path / extra_dataset / "set.000" / "box.npy"
            ).shape[0]
        del extra_dataset
    else:
        del extra_datasets

    # Total
    trained_count = initial_count + added_auto_count + added_adhoc_count + extra_count
    arcann_logger.debug(
        f"trained_count: {trained_count} = {initial_count} + {added_auto_count} + {added_adhoc_count} + {extra_count}"
    )
    arcann_logger.debug(f"dp_train_input_datasets: {dp_train_input_datasets}")

    # Update the inputs with the sets
    dp_train_input["training"]["training_data"]["systems"] = dp_train_input_datasets

    # Update the training JSON
    training_json = {
        **training_json,
        "training_datasets": training_datasets,
        "trained_count": trained_count,
        "initial_count": initial_count,
        "added_auto_count": added_auto_count,
        "added_adhoc_count": added_adhoc_count,
        "added_auto_iter_count": added_auto_iter_count,
        "added_adhoc_iter_count": added_adhoc_iter_count,
        "extra_count": extra_count,
    }
    arcann_logger.debug(f"training_json: {training_json}")

    del training_datasets
    del trained_count, initial_count, extra_count
    del (
        added_auto_count,
        added_adhoc_count,
        added_auto_iter_count,
        added_adhoc_iter_count,
    )

    # Here calculate the parameters
    # decay_steps it auto-recalculated as funcion of trained_count
    arcann_logger.debug(f"training_json - decay_steps: {training_json['decay_steps']}")
    arcann_logger.debug(
        f"current_input_json - decay_steps: {current_input_json['decay_steps']}"
    )
    if not training_json["decay_steps_fixed"]:
        decay_steps = calculate_decay_steps(
            training_json["trained_count"], training_json["decay_steps"]
        )
        arcann_logger.debug(f"Recalculating decay_steps")
        # Update the training JSON and the merged input JSON
        training_json["decay_steps"] = decay_steps
        current_input_json["decay_steps"] = decay_steps
    else:
        decay_steps = training_json["decay_steps"]
    arcann_logger.debug(f"decay_steps: {decay_steps}")
    arcann_logger.debug(f"training_json - decay_steps: {training_json['decay_steps']}")
    arcann_logger.debug(
        f"current_input_json - decay_steps: {current_input_json['decay_steps']}"
    )

    # numb_steps and decay_rate
    arcann_logger.debug(
        f"training_json - numb_steps / decay_rate: {training_json['numb_steps']} / {training_json['decay_rate']}"
    )
    arcann_logger.debug(
        f"current_input_json - numb_steps / decay_rate: {current_input_json['numb_steps']} / {current_input_json['decay_rate']}"
    )
    numb_steps = training_json["numb_steps"]
    decay_rate_new = calculate_decay_rate(
        numb_steps,
        training_json["start_lr"],
        training_json["stop_lr"],
        training_json["decay_steps"],
    )
    while decay_rate_new < training_json["decay_rate"]:
        numb_steps = numb_steps + 10000
        decay_rate_new = calculate_decay_rate(
            numb_steps,
            training_json["start_lr"],
            training_json["stop_lr"],
            training_json["decay_steps"],
        )
    # Update the training JSON and the merged input JSON
    training_json["numb_steps"] = int(numb_steps)
    training_json["decay_rate"] = decay_rate_new
    current_input_json["numb_steps"] = int(numb_steps)
    current_input_json["decay_rate"] = decay_rate_new
    arcann_logger.debug(f"numb_steps: {numb_steps}")
    arcann_logger.debug(f"decay_rate: {decay_rate_new}")
    arcann_logger.debug(
        f"training_json - numb_steps / decay_rate: {training_json['numb_steps']} / {training_json['decay_rate']}"
    )
    arcann_logger.debug(
        f"current_input_json - numb_steps / decay_rate: {current_input_json['numb_steps']} / {current_input_json['decay_rate']}"
    )

    del decay_steps, numb_steps, decay_rate_new

    dp_train_input["training"]["numb_steps"] = training_json["numb_steps"]
    dp_train_input["learning_rate"]["decay_steps"] = training_json["decay_steps"]
    dp_train_input["learning_rate"]["stop_lr"] = training_json["stop_lr"]

    # Set booleans in the training JSON
    training_json = {
        **training_json,
        "is_prepared": True,
        "is_launched": False,
        "is_checked": False,
        "is_freeze_launched": False,
        "is_frozen": False,
        "is_compress_launched": False,
        "is_compressed": False,
        "is_incremented": False,
    }

    # Rsync data to local data
    localdata_path = current_path / "data"
    localdata_path.mkdir(exist_ok=True)
    for dp_train_input_dataset in dp_train_input_datasets:
        subprocess.run(
            [
                "rsync",
                "-a",
                f"{training_path / (dp_train_input_dataset.rsplit('/', 1)[0])}",
                f"{localdata_path}",
            ]
        )
    del dp_train_input_dataset, localdata_path, dp_train_input_datasets

    # Change some inside output
    dp_train_input["training"]["disp_file"] = "lcurve.out"
    dp_train_input["training"]["save_ckpt"] = "model.ckpt"

    arcann_logger.debug(f"training_json: {training_json}")
    arcann_logger.debug(f"user_input_json: {user_input_json}")
    arcann_logger.debug(f"current_input_json: {current_input_json}")
    arcann_logger.debug(f"default_input_json: {default_input_json}")
    arcann_logger.debug(f"previous_training_json: {previous_training_json}")

    # Create the inputs/jobfiles for each NNP with random SEED

    # Walltime
    if (
        "job_walltime_train_h" in user_input_json
        and user_input_json["job_walltime_train_h"] > 0
    ):
        walltime_approx_s = int(user_input_json["job_walltime_train_h"] * 3600)
        mean_s_per_step = walltime_approx_s / training_json["numb_steps"]
        arcann_logger.debug(
            f"job_walltime_train_h: {user_input_json['job_walltime_train_h']}"
        )
    elif (
        "mean_s_per_step" in user_input_json and user_input_json["mean_s_per_step"] > 0
    ):
        walltime_approx_s = int(
            np.ceil((training_json["numb_steps"] * user_input_json["mean_s_per_step"]))
        )
        mean_s_per_step = walltime_approx_s / training_json["numb_steps"]
        arcann_logger.debug(f"mean_s_per_step: {user_input_json['mean_s_per_step']}")
    else:
        if curr_iter == 0:
            # This is rounded up to the next hour
            walltime_approx_s = int(
                np.ceil(
                    training_json["numb_steps"]
                    * default_input_json["mean_s_per_step"]
                    / 3600
                )
                * 3600
            )
            mean_s_per_step = walltime_approx_s / training_json["numb_steps"]
        else:
            walltime_approx_s = int(
                np.ceil(
                    training_json["numb_steps"]
                    * previous_training_json["mean_s_per_step"]
                    * 1.5
                    / 3600
                )
                * 3600
            )
            mean_s_per_step = walltime_approx_s / training_json["numb_steps"]

    current_input_json["job_walltime_train_h"] = float(walltime_approx_s / 3600)
    current_input_json["mean_s_per_step"] = mean_s_per_step
    training_json["job_walltime_train_h"] = float(walltime_approx_s / 3600)
    training_json["mean_s_per_step"] = mean_s_per_step
    arcann_logger.debug(f"walltime_approx_s: {walltime_approx_s}")
    arcann_logger.debug(f"mean_s_per_step: {mean_s_per_step}")

    for nnp in range(1, main_json["nnp_count"] + 1):
        local_path = current_path / f"{nnp}"
        local_path.mkdir(exist_ok=True)
        check_directory(local_path)

        random.seed()
        random_0_1000 = random.randrange(0, 1000)

        replace_values_by_key_name(
            dp_train_input, "seed", int(f"{nnp}{random_0_1000}{padded_curr_iter}")
        )

        dp_train_input_file = (Path(f"{nnp}") / "training.json").resolve()

        write_json_file(
            dp_train_input, dp_train_input_file, enable_logging=False, read_only=True
        )

        job_file = replace_in_slurm_file_general(
            master_job_file,
            machine_spec,
            walltime_approx_s,
            machine_walltime_format,
            training_json["job_email"],
        )

        # Replace the inputs/variables in the job file
        job_file = replace_substring_in_string_list(
            job_file, "_R_DEEPMD_VERSION_", f"{training_json['deepmd_model_version']}"
        )
        job_file = replace_substring_in_string_list(
            job_file, "_R_DEEPMD_INPUT_FILE_", "training.json"
        )
        job_file = replace_substring_in_string_list(
            job_file, "_R_DEEPMD_LOG_FILE_", "training.log"
        )
        job_file = replace_substring_in_string_list(
            job_file, "_R_DEEPMD_OUTPUT_FILE_", "training.out"
        )

        string_list_to_textfile(
            local_path / f"job_deepmd_train_{machine_spec['arch_type']}_{machine}.sh",
            job_file,
            read_only=True,
        )
        del job_file, local_path, dp_train_input_file, random_0_1000

    del nnp, walltime_approx_s, dp_train_input, mean_s_per_step

    # Dump the JSON files (main, training and current input)
    arcann_logger.info(f"-" * 88)
    write_json_file(main_json, (control_path / "config.json"), read_only=True)
    write_json_file(
        training_json,
        (control_path / f"training_{padded_curr_iter}.json"),
        read_only=True,
    )
    backup_and_overwrite_json_file(
        current_input_json, (current_path / "used_input.json"), read_only=True
    )

    # End
    arcann_logger.info(f"-" * 88)
    arcann_logger.info(
        f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a success!"
    )

    # Cleaning
    del current_path, control_path, training_path, data_path
    del (
        default_input_json,
        default_input_json_present,
        user_input_json,
        user_input_json_present,
        user_input_json_filename,
    )
    del (
        main_json,
        current_input_json,
        training_json,
        previous_training_json,
        labeling_json,
    )
    del user_machine_keyword
    del curr_iter, padded_curr_iter
    del (
        machine,
        machine_spec,
        machine_walltime_format,
        machine_job_scheduler,
        machine_launch_command,
        machine_max_jobs,
        machine_max_array_size,
    )
    del master_job_file

    arcann_logger.debug(f"LOCAL")
    arcann_logger.debug(f"{locals()}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4:
        main(
            "training",
            "prepare",
            Path(sys.argv[1]),
            fake_machine=sys.argv[2],
            user_input_json_filename=sys.argv[3],
        )
    else:
        pass
