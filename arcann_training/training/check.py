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
import re

# Non-standard imports
import numpy as np

# Local imports
from arcann_training.common.check import validate_step_folder
from arcann_training.common.list import textfile_to_string_list
from arcann_training.common.json import (
    load_json_file,
    write_json_file,
    find_key_in_dict,
)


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

    # Get control path, load the main JSON and the training JSON
    control_path = training_path / "control"
    main_json = load_json_file((control_path / "config.json"))
    training_json = load_json_file((control_path / f"training_{padded_curr_iter}.json"))

    # Check if we can continue
    if not training_json["is_launched"]:
        arcann_logger.error(f"Lock found. Please execute 'training launch' first.")
        arcann_logger.error(f"Aborting...")
        return 1

    # MACE: a run is done when mace_run_train has written <nnp>/mace_<nnp>_
    # <iter>.model and logged its final "Done" line to <nnp>/training.log
    # (the stem the Chunk-2 job template redirects to). No checkpoint
    # renaming, no neighbor-list parsing. mean_s_per_step is left as
    # training/prepare.py set it (observed epoch timing lands in MACE's
    # results/*.txt, not training.log -- parsing it is a later refinement).
    # MACE's logger prefixes every line with "<timestamp> INFO: ", so the
    # final marker lands as "... INFO: Done", not a bare "Done".
    if main_json.get("mlip_engine", "deepmd") == "mace":
        completed_count = 0
        for nnp in range(1, main_json["nnp_count"] + 1):
            local_path = current_path / f"{nnp}"
            model_file = local_path / f"mace_{nnp}_{padded_curr_iter}.model"
            log_file = local_path / "training.log"
            log_done = (
                log_file.is_file()
                and any(
                    line.rstrip().endswith("Done")
                    for line in textfile_to_string_list(log_file)[-20:]
                )
            )
            if model_file.is_file() and log_done:
                completed_count += 1
            else:
                arcann_logger.critical(f"MACE Train - '{nnp}' not finished/failed.")
            del local_path, model_file, log_file, log_done
        del nnp
        force_done = completed_count == main_json["nnp_count"]

        # Centroid (electron-position) model: part of hydrated_electron_mode
        # (see training/prepare.py). When off, there's nothing to wait on,
        # so it's trivially "done".
        centroid_done = True
        if main_json.get("hydrated_electron_mode", False):
            # training/prepare.py staged one job per committee member in
            # <iter>-training/centroid/<m>/ and training/launch.py sbatched
            # them. Member done = centroid_<m>_<iter>.model written, rsynced to
            # NNP/, and train_centroid.py's final "best valid RMSE:" line in its
            # log.
            centroid_nb_models = training_json.get("centroid_nb_models", 1)
            nnp_dir = training_path / "NNP"
            for member in range(1, centroid_nb_models + 1):
                member_dir = current_path / "centroid" / f"{member}"
                member_name = f"centroid_{member}_{padded_curr_iter}.model"
                member_log = member_dir / "training.log"
                member_done = (
                    (member_dir / member_name).is_file()
                    and (nnp_dir / member_name).is_file()
                    and member_log.is_file()
                    and any(
                        line.strip().startswith("best valid RMSE:")
                        for line in textfile_to_string_list(member_log)[-20:]
                    )
                )
                if not member_done:
                    arcann_logger.critical(
                        f"MACE Centroid Train - '{member}' not finished/failed."
                    )
                    centroid_done = False
            # Member 1 doubles as the single model exploration propagates with.
            if not (nnp_dir / f"centroid_{padded_curr_iter}.model").is_file():
                arcann_logger.critical(
                    f"MACE Centroid Train - NNP/centroid_{padded_curr_iter}.model missing."
                )
                centroid_done = False
            if centroid_done:
                training_json["is_centroid_checked"] = True

        if force_done and centroid_done:
            training_json["is_checked"] = True

        write_json_file(
            training_json,
            (control_path / f"training_{padded_curr_iter}.json"),
            read_only=True,
        )

        arcann_logger.info(f"-" * 88)
        if force_done and centroid_done:
            arcann_logger.info(
                f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a success!"
            )
            return 0
        arcann_logger.critical(
            f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a failure!"
        )
        arcann_logger.critical(f"Some MACE Train did not finished correctly.")
        arcann_logger.critical(f"Please check manually before re-exectuing this step.")
        arcann_logger.critical(f"Aborting...")
        return 1

    # Check the normal termination of the training phase
    # Counters
    # s_per_step_per_step_size = []
    training_times = []
    step_sizes = []
    completed_count = 0
    min_nbor_dist = None
    max_nbor_size = None
    training_input_json = None

    for nnp in range(1, main_json["nnp_count"] + 1):
        local_path = current_path / f"{nnp}"
        if (local_path / "training.log").is_file():
            training_out = textfile_to_string_list((local_path / "training.log"))
        elif (local_path / "training.out").is_file():
            training_out = textfile_to_string_list((local_path / "training.out"))
        else:
            training_out = []
        if training_out:
            # Finished correctly
            if any("finished training" in s for s in training_out):

                training_out_time = [s for s in training_out if "total wall time" in s]

                batch_pattern = r"batch\s*(\d+)\b"
                time_pattern = r"wall time = (\d+\.\d+) s"

                if min_nbor_dist is None or max_nbor_size is None:
                    for log_text in training_out:
                        if "min nbor dist" in log_text:
                            min_nbor_dist_match = re.search(
                                r"min nbor dist: ([\d\.]+)", log_text
                            )
                            if min_nbor_dist_match:
                                min_nbor_dist = float(min_nbor_dist_match.group(1))
                        elif "max nbor size" in log_text:
                            max_nbor_size_match = re.search(
                                r"max nbor size: \[([ \d]+)\]", log_text
                            )
                            if max_nbor_size_match:
                                max_nbor_size = [
                                    int(n) for n in max_nbor_size_match.group(1).split()
                                ]

                if training_input_json is None:
                    training_input_json = load_json_file(local_path / "training.json")

                batch_numbers = []

                for entry in training_out_time:
                    batch_match = re.search(batch_pattern, entry)
                    time_match = re.search(time_pattern, entry)

                    if batch_match and time_match:
                        batch_number = int(batch_match.group(1))
                        training_time = float(time_match.group(1))

                        batch_numbers.append(batch_number)
                        training_times.append(training_time)

                del entry, batch_match, time_match, batch_number, training_time
                del time_pattern, batch_pattern

                for suffix in ["index", "meta", "data-00000-of-00001"]:
                    if (
                        local_path / f"model.ckpt-{batch_numbers[-1]}.{suffix}"
                    ).is_file():
                        (
                            local_path / f"model.ckpt-{batch_numbers[-1]}.{suffix}"
                        ).rename(local_path / f"model.ckpt.{suffix}")
                del suffix

                step_sizes.extend(np.diff(batch_numbers))
                del batch_numbers
                completed_count += 1
            else:
                arcann_logger.critical(f"DP Train - '{nnp}' not finished/failed.")
            del training_out, training_out_time
        else:
            arcann_logger.critical(f"DP Train - '{nnp}' still running/no outfile.")
        del local_path
    del nnp
    arcann_logger.debug(f"completed_count: {completed_count}")

    # Infos
    if min_nbor_dist is not None:
        training_json["min_nbor_dist"] = min_nbor_dist
        arcann_logger.info(f"Your minimum neighbor distance is: {min_nbor_dist:.3f}")
        if min_nbor_dist < 0.1:
            arcann_logger.warning(
                f"Your minimum neighbor distance is lower than 0.1 Angstrom."
            )
            arcann_logger.warning(f"You might have a funky system.")

    if max_nbor_size is not None:
        training_json["max_nbor_size"] = max_nbor_size
        arcann_logger.info(
            f"In the training datasets, the maximum number of type-i neighbors of an atom is: {max_nbor_size}"
        )
        arcann_logger.info(f"Your type map was: {main_json['type_map']}")
        arcann_logger.info(f"The total is: {sum(max_nbor_size)}")
        selection_list = find_key_in_dict(training_input_json, "sel")
        arcann_logger.info(
            f"In the training parameters, the expected maximum number of type-i neighbors of an atom was: {selection_list[0]} (keyword 'sel')."
        )
        if sum(max_nbor_size) > sum(selection_list[0]):
            arcann_logger.warning(
                f"The maximum number of type-i neighbors of an atom is higher than the expected maximum number of type-i neighbors of an atom (keyword 'sel')."
            )
            arcann_logger.warning(f"Please correct this.")
        if sum(selection_list[0]) > 2.0 * sum(max_nbor_size):
            arcann_logger.warning(
                f"The expected maximum number of type-i neighbors of an atom is at least 100% larger that the ones present in the training datasets."
            )
            arcann_logger.warning(
                f"You may want to decrease the expected maximum number of type-i neighbors of an atom (keyword 'sel')."
            )

    arcann_logger.info(f"-" * 88)
    # Update the boolean in the training JSON
    if completed_count == main_json["nnp_count"]:
        training_json["is_checked"] = True

    # If not empty
    if training_times and step_sizes:
        training_json["mean_s_per_step"] = np.average(training_times) / np.average(
            step_sizes
        )
        training_json["median_s_per_step"] = np.median(training_times) / np.average(
            step_sizes
        )
        training_json["stdeviation_s_per_step"] = np.std(training_times) / np.average(
            step_sizes
        )
    else:
        training_json["mean_s_per_step"] = -1
        training_json["median_s_per_step"] = -1
        training_json["stdeviation_s_per_step"] = -1

    arcann_logger.debug(f"mean_s_per_step: {training_json['mean_s_per_step']}")
    arcann_logger.debug(f"median_s_per_step: {training_json['median_s_per_step']}")
    arcann_logger.debug(
        f"stdeviation_s_per_step: {training_json['stdeviation_s_per_step']}"
    )

    del training_times, step_sizes
    # Dump the JSON files (training)
    write_json_file(
        training_json,
        (control_path / f"training_{padded_curr_iter}.json"),
        read_only=True,
    )

    # End
    arcann_logger.info(f"-" * 88)
    if completed_count == main_json["nnp_count"]:
        arcann_logger.info(
            f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a success!"
        )
    else:
        arcann_logger.critical(
            f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a failure!"
        )
        arcann_logger.critical(f"Some DP Train did not finished correctly.")
        arcann_logger.critical(f"Please check manually before re-exectuing this step.")
        arcann_logger.critical(f"Aborting...")
        return 1
    del completed_count

    # Cleaning
    del current_path, control_path, training_path
    del user_input_json_filename
    del main_json, training_json
    del curr_iter, padded_curr_iter

    arcann_logger.debug(f"LOCAL")
    arcann_logger.debug(f"{locals()}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4:
        main(
            "training",
            "check",
            Path(sys.argv[1]),
            fake_machine=sys.argv[2],
            user_input_json_filename=sys.argv[3],
        )
    else:
        pass
