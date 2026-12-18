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
import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import re

# Non-standard library imports
import numpy as np

# Local imports
from arcann_training.common.json import (
    load_json_file,
    write_json_file,
    get_key_in_dict,
    load_default_json_file,
    backup_and_overwrite_json_file,
)
from arcann_training.common.list import textfile_to_string_list, string_list_to_textfile
from arcann_training.common.check import (
    validate_step_folder,
    check_vmd,
    check_dcd_is_valid,
    check_nc_is_valid,
)


# LAMMPS explorations whose driver checkpoints (user_files/he_mace_lammps.py):
# a trajectory that stopped before its walltime with <prefix>.ckpt.json and no
# "Total wall time:" is resubmitted from its checkpoint by this check, at most
# MAX_RESUBMISSIONS times. Each run dir keeps the last resubmission in RESUME_FILE.
MAX_RESUBMISSIONS = 20
RESUME_FILE = "arcann_resume.json"
# The job script appends a line to FAILED_FILE each time the MD exits with an
# error (a crash, not a walltime stop/kill). A crashed run is resumed from its
# checkpoint at most MAX_CRASH_RETRIES times.
FAILED_FILE = "md_failed.txt"
MAX_CRASH_RETRIES = 1


def slurm_jobs_active(job_ids) -> bool:
    """True if any of the Slurm job ids (e.g. '1234' or '1234_5') is still
    pending or running. When squeue cannot answer, err on the active side so
    nothing is resubmitted twice."""
    job_ids = [str(_) for _ in job_ids if _]
    if not job_ids:
        return False
    if shutil.which("squeue") is None:
        return True
    result = subprocess.run(
        ["squeue", "-h", "-o", "%i", "-j", ",".join(job_ids)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 and "Invalid job id" not in result.stderr:
        return True
    return bool(result.stdout.strip())


def recover_job_dirs(local_path: Path) -> bool:
    """Return True if a job for this trajectory is still queued/running.
    Otherwise move the files of JOB-<id> work dirs left by killed jobs back
    into the run dir (so their checkpoint and outputs are seen)."""
    arcann_logger = logging.getLogger("ArcaNN")
    job_dirs = [
        _ for _ in local_path.glob("JOB-*") if _.is_dir() and not _.is_symlink()
    ]
    job_ids = [_.name[len("JOB-") :] for _ in job_dirs]
    if (local_path / RESUME_FILE).is_file():
        job_ids.append(load_json_file(local_path / RESUME_FILE).get("job"))
    if slurm_jobs_active(job_ids):
        return True
    for job_dir in job_dirs:
        arcann_logger.warning(f"'{job_dir}': left by a killed job, recovering its files.")
        for item in job_dir.iterdir():
            if item.is_symlink():
                item.unlink()
            elif item.is_file():
                item.replace(local_path / item.name)
        try:
            job_dir.rmdir()
        except OSError:
            arcann_logger.warning(f"'{job_dir}': leftover files, check manually.")
    for link in local_path.glob("JOB-*"):
        if link.is_symlink() and not link.exists():
            link.unlink()
    return False


def resubmit_from_checkpoints(current_path: Path, exploration_type: str, to_resume: list) -> int:
    """Resubmit the given trajectories (run dirs) as one array job of
    job-array_<type>-deepmd_explore_*.sh with only their indexes. Returns the
    number resubmitted."""
    arcann_logger = logging.getLogger("ArcaNN")
    job_files = sorted(current_path.glob(f"job-array_{exploration_type}-deepmd_explore_*.sh"))
    if len(job_files) != 1:
        arcann_logger.error(
            f"Expected one job-array_{exploration_type}-deepmd_explore_*.sh, found {len(job_files)}: not resubmitting."
        )
        return 0
    job_file = job_files[0]
    params_file = current_path / job_file.name.replace("job-array_", "job-array-params_").replace(".sh", ".lst")
    if not params_file.is_file() or shutil.which("sbatch") is None:
        arcann_logger.error(f"'{params_file.name}' or sbatch missing: not resubmitting.")
        return 0
    # line 1 is the header; array task N reads line N + 2 (1-based)
    task_index = {}
    for line_index, line in enumerate(params_file.read_text().splitlines()[1:]):
        task_index[line.split("/")[0]] = line_index
    tasks = {}
    for local_path in to_resume:
        key = "_".join(local_path.relative_to(current_path).parts)
        if key not in task_index:
            arcann_logger.error(f"'{local_path}' not in '{params_file.name}': not resubmitting it.")
            continue
        tasks[task_index[key]] = local_path
    if not tasks:
        return 0
    array = ",".join(str(_) for _ in sorted(tasks))
    result = subprocess.run(
        ["sbatch", f"--array={array}", f"./{job_file.name}"],
        cwd=current_path,
        capture_output=True,
        text=True,
    )
    match = re.search(r"Submitted batch job (\d+)", result.stdout)
    if result.returncode != 0 or not match:
        arcann_logger.error(f"Resubmission failed: {result.stdout.strip()} {result.stderr.strip()}")
        return 0
    job_id = match.group(1)
    arcann_logger.info(f"Resubmitted {len(tasks)} trajectories from checkpoints: job {job_id}, array {array}.")
    for index, local_path in tasks.items():
        resume_json = local_path / RESUME_FILE
        count = load_json_file(resume_json).get("count", 0) if resume_json.is_file() else 0
        with open(resume_json, "w") as f:
            json.dump(
                {
                    "job": f"{job_id}_{index}",
                    "count": count + 1,
                    "submitted": datetime.now().isoformat(timespec="seconds"),
                },
                f,
                indent=4,
            )
    return len(tasks)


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

    # Load the default input JSON
    default_input_json = load_default_json_file(
        deepmd_iterative_path / "assets" / "default_config.json"
    )[current_step]
    default_input_json_present = bool(default_input_json)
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

    # If the used input JSON is present, load it
    if (current_path / "used_input.json").is_file():
        current_input_json = load_json_file((current_path / "used_input.json"))
    else:
        arcann_logger.warning(f"No used_input.json found. Starting with empty one.")
        arcann_logger.warning(
            f"You should avoid this by not deleting the used_input.json file."
        )
        current_input_json = {}
    arcann_logger.debug(f"current_input_json: {current_input_json}")

    # Get control path, load the main JSON and the exploration JSON
    control_path = training_path / "control"
    main_json = load_json_file((control_path / "config.json"))
    exploration_json = load_json_file(
        (control_path / f"exploration_{padded_curr_iter}.json")
    )

    # Load the previous exploration JSON and training JSON
    if curr_iter > 0:
        prev_iter = curr_iter - 1
        padded_prev_iter = str(prev_iter).zfill(3)
        previous_training_json = load_json_file(
            (control_path / f"training_{padded_prev_iter}.json")
        )
        if prev_iter > 0:
            previous_exploration_json = load_json_file(
                (control_path / ("exploration_" + padded_prev_iter + ".json"))
            )
        else:
            previous_exploration_json = {}
    else:
        previous_training_json = {}
        previous_exploration_json = {}

    # Check if we can continue
    if not exploration_json["is_launched"]:
        arcann_logger.error(f"Lock found. Execute first: exploration launch.")
        arcann_logger.error(f"Aborting...")
        return 1
    
    # Check if the vmd package is installed
    vmd_bin = check_vmd(
        get_key_in_dict(
            "vmd_path", user_input_json, previous_exploration_json, default_input_json
        )
    )
    current_input_json["vmd_path"] = vmd_bin
    

    exploration_json["vmd_path"] = vmd_bin

    # Check the normal termination of the exploration phase
    # Counters
    completed_count = 0
    skipped_count = 0
    forced_count = 0
    failed_explorations_list = []
    running_count = 0
    to_resume = {}
    # Checkpoint/resume only exists in the hydrated-electron MACE driver
    hydrated_electron_mode = main_json.get("hydrated_electron_mode", False)

    for system_auto_index, system_auto in enumerate(main_json["systems_auto"]):
        # Counters
        average_per_step = 0
        system_count = 0
        timings = []
        # Update the exploration config JSON
        exploration_json["systems_auto"][system_auto] = {
            **exploration_json["systems_auto"][system_auto],
            "completed_count": 0,
            "forced_count": 0,
            "skipped_count": 0,
        }

        for it_nnp in range(1, main_json["nnp_count"] + 1):
            for it_number in range(
                1, exploration_json["systems_auto"][system_auto]["traj_count"] + 1
            ):
                local_path = (
                    Path(".").resolve()
                    / str(system_auto)
                    / str(it_nnp)
                    / (str(it_number).zfill(5))
                )
                arcann_logger.debug(f"Checking local_path: {local_path}")

                # If there is a skip, we skip
                if (local_path / "skip").is_file():
                    skipped_count += 1
                    exploration_json["systems_auto"][system_auto]["skipped_count"] += 1
                    arcann_logger.warning(f"'{local_path}' skipped.")
                    continue

                # LAMMPS
                if (
                    exploration_json["systems_auto"][system_auto]["exploration_type"]
                    == "lammps"
                ):
                    traj_file = (
                        local_path / f"{system_auto}_{it_nnp}_{padded_curr_iter}.dcd"
                    )
                    lammps_output_file = (
                        local_path / f"{system_auto}_{it_nnp}_{padded_curr_iter}.log"
                    )
                    model_deviation_filename = (
                        local_path
                        / f"model_devi_{system_auto}_{it_nnp}_{padded_curr_iter}.out"
                    )
                    checkpoint_file = (
                        local_path
                        / f"{system_auto}_{it_nnp}_{padded_curr_iter}.ckpt.json"
                    )

                    # Still queued/running? (else recover dirs of killed jobs)
                    if hydrated_electron_mode and recover_job_dirs(local_path):
                        running_count += 1
                        arcann_logger.info(f"'{local_path}': job still queued/running.")
                        continue

                    # Unfinished with a checkpoint: resubmit (walltime stop/kill)
                    if (
                        hydrated_electron_mode
                        and checkpoint_file.is_file()
                        and not (local_path / "force").is_file()
                        and not (
                            lammps_output_file.is_file()
                            and any(
                                "Total wall time:" in f
                                for f in textfile_to_string_list(lammps_output_file)
                            )
                        )
                    ):
                        resume_json = local_path / RESUME_FILE
                        resubmissions = (
                            load_json_file(resume_json).get("count", 0)
                            if resume_json.is_file()
                            else 0
                        )
                        checkpoint = load_json_file(checkpoint_file)
                        failed_file = local_path / FAILED_FILE
                        crashes = (
                            len(textfile_to_string_list(failed_file))
                            if failed_file.is_file()
                            else 0
                        )
                        if crashes > MAX_CRASH_RETRIES:
                            arcann_logger.critical(
                                f"'{local_path}': MD crashed {crashes} times (see {FAILED_FILE} and the .log), not resubmitting."
                                f" Fix it, or delete {FAILED_FILE} to retry, or create 'skip'."
                            )
                            failed_explorations_list.append(f"{local_path}")
                            continue
                        if resubmissions < MAX_RESUBMISSIONS:
                            to_resume.setdefault("lammps", []).append(local_path)
                            arcann_logger.info(
                                f"'{local_path}': stopped at step {checkpoint['step']}/{checkpoint['nsteps']}, will resume."
                            )
                            continue
                        arcann_logger.critical(
                            f"'{local_path}': already resubmitted {resubmissions} times (max {MAX_RESUBMISSIONS})."
                        )
                        failed_explorations_list.append(f"{local_path}")
                        continue

                    # Log if files are missing.
                    if not all(
                        [
                            traj_file.is_file(),
                            lammps_output_file.is_file(),
                            model_deviation_filename.is_file(),
                        ]
                    ):
                        arcann_logger.critical(
                            f"'{local_path}': missing files. Check manually."
                        )
                        del lammps_output_file, traj_file, model_deviation_filename
                        continue

                    # Check if DCD is unreadable
                    if not check_dcd_is_valid(traj_file, vmd_bin):
                        (local_path / "skip").touch(exist_ok=True)
                        skipped_count += 1
                        exploration_json["systems_auto"][system_auto][
                            "skipped_count"
                        ] += 1
                        arcann_logger.warning(f"'{traj_file}' present but invalid.")
                        arcann_logger.warning(f"'{local_path}' auto-skipped.")
                        del lammps_output_file, traj_file, model_deviation_filename
                        continue

                    # Check if output is valid (or forced)
                    lammps_output = textfile_to_string_list(lammps_output_file)
                    if (local_path / "force").is_file():
                        forced_count += 1
                        exploration_json["systems_auto"][system_auto][
                            "forced_count"
                        ] += 1
                        arcann_logger.warning(f"'{local_path}' forced.")
                    elif any("Total wall time:" in f for f in lammps_output):
                        system_count += 1
                        completed_count += 1
                        exploration_json["systems_auto"][system_auto][
                            "completed_count"
                        ] += 1
                        timings_str = [
                            zzz for zzz in lammps_output if "Loop time of" in zzz
                        ]
                        timings.append(float(timings_str[0].split(" ")[3]))
                        del timings_str
                    else:
                        failed_explorations_list.append(f"{lammps_output_file.parent}")
                        arcann_logger.critical(
                            f"'{lammps_output_file}' failed. Check manually."
                        )
                    del (
                        lammps_output,
                        lammps_output_file,
                        traj_file,
                        model_deviation_filename,
                    )

                elif (
                    exploration_json["systems_auto"][system_auto]["exploration_type"]
                    == "sander_emle"
                ):
                    traj_file = (
                        local_path / f"{system_auto}_{it_nnp}_{padded_curr_iter}.nc"
                    )
                    sander_emle_output_file = (
                        local_path / f"{system_auto}_{it_nnp}_{padded_curr_iter}.log"
                    )
                    model_deviation_filename = (
                        local_path
                        / f"model_devi_{system_auto}_{it_nnp}_{padded_curr_iter}.out"
                    )

                    # Log if files are missing.
                    if not all(
                        [
                            traj_file.is_file(),
                            sander_emle_output_file.is_file(),
                            model_deviation_filename.is_file(),
                        ]
                    ):
                        arcann_logger.critical(
                            f"'{local_path}': missing files. Check manually."
                        )
                        del sander_emle_output_file, traj_file, model_deviation_filename
                        continue

                    # Check if NC is unreadable
                    if not check_nc_is_valid(traj_file, vmd_bin):
                        (local_path / "skip").touch(exist_ok=True)
                        skipped_count += 1
                        exploration_json["systems_auto"][system_auto][
                            "skipped_count"
                        ] += 1
                        arcann_logger.warning(f"'{traj_file}' present but invalid.")
                        arcann_logger.warning(f"'{local_path}' auto-skipped.")
                        del sander_emle_output_file, traj_file, model_deviation_filename
                        continue

                    # Check if output is valid (or forced)
                    sander_emle_ouput = textfile_to_string_list(sander_emle_output_file)
                    if (local_path / "force").is_file():
                        forced_count += 1
                        exploration_json["systems_auto"][system_auto][
                            "forced_count"
                        ] += 1
                        arcann_logger.warning(f"'{local_path}' forced.")
                    elif any(
                        "Average timings for all steps" in f for f in sander_emle_ouput
                    ):
                        system_count += 1
                        completed_count += 1
                        exploration_json["systems_auto"][system_auto][
                            "completed_count"
                        ] += 1
                        timings_str = [
                            zzz for zzz in sander_emle_ouput if "Elapsed(s) = " in zzz
                        ]
                        pattern = r"Elapsed\(s\) =\s*([\d.]+)"
                        matches = re.findall(pattern, timings_str[0])
                        timings.append(float(matches[0]))
                        del timings_str
                    else:
                        failed_explorations_list.append(f"{lammps_output_file.parent}")
                        arcann_logger.critical(
                            f"'{sander_emle_output_file}' failed. Check manually."
                        )
                    del (
                        sander_emle_ouput,
                        sander_emle_output_file,
                        traj_file,
                        model_deviation_filename,
                    )

                # i-PI
                elif (
                    exploration_json["systems_auto"][system_auto]["exploration_type"]
                    == "i-PI"
                ):
                    ipi_output_file = (
                        local_path
                        / f"{system_auto}_{it_nnp}_{padded_curr_iter}.i-PI.server.log"
                    )

                    # Log if files are missing.
                    if not ipi_output_file.is_file():
                        arcann_logger.critical(
                            f"'{local_path}': missing files. Check manually."
                        )
                        del ipi_output_file
                        continue

                    # Check if output is valid (or forced)
                    ipi_output = textfile_to_string_list(ipi_output_file)
                    if (local_path / "force").is_file():
                        forced_count += 1
                        exploration_json["systems_auto"][system_auto][
                            "forced_count"
                        ] += 1
                        arcann_logger.warning(f"'{local_path}' forced.")
                    elif any("SIMULATION: Exiting cleanly" in f for f in ipi_output):
                        system_count += 1
                        completed_count += 1
                        exploration_json["systems_auto"][system_auto][
                            "completed_count"
                        ] += 1
                        ipi_time = [
                            zzz
                            for zzz in ipi_output
                            if "Average timings at MD step" in zzz
                        ]
                        ipi_time2 = [
                            zzz[zzz.index("step:") + len("step:") : zzz.index("\n")]
                            for zzz in ipi_time
                        ]
                        timings.append(
                            np.average(np.asarray(ipi_time2, dtype="float32"))
                        )
                        del ipi_time, ipi_time2
                    else:
                        failed_explorations_list.append(f"{lammps_output_file.parent}")
                        arcann_logger.critical(
                            f"'{ipi_output_file}' failed. Check manually."
                        )
                        del ipi_output
                    del ipi_output_file
                else:
                    arcann_logger.error(
                        f"'{exploration_json['exploration_type']}' unknown. Check manually."
                    )
                    return 1
                del local_path

        # timings = timings_sum / system_count

        if (
            exploration_json["systems_auto"][system_auto]["exploration_type"]
            == "lammps"
        ):
            average_per_step = (
                np.array(timings)
                / exploration_json["systems_auto"][system_auto]["nb_steps"]
            )
        elif (
            exploration_json["systems_auto"][system_auto]["exploration_type"]
            == "sander_emle"
        ):
            average_per_step = (
                np.array(timings)
                / exploration_json["systems_auto"][system_auto]["nb_steps"]
            )
        elif (
            exploration_json["systems_auto"][system_auto]["exploration_type"] == "i-PI"
        ):
            average_per_step = np.array(timings)
        else:
            average_per_step = np.NaN

        if np.isnan(np.average(average_per_step)) and prev_iter > 0:
            arcann_logger.warning(f"Using previous mean_s_per_step for '{system_auto}'")
            for timings_key in [
                "mean_s_per_step",
                "median_s_per_step",
                "stdeviation_s_per_step",
            ]:
                exploration_json["systems_auto"][system_auto][timings_key] = (
                    previous_exploration_json["systems_auto"][system_auto][timings_key]
                )
            del timings_key
        elif np.isnan(np.average(average_per_step)) and prev_iter == 0:
            if "job_walltime_h" in current_input_json:
                arcann_logger.warning(
                    f"Using job_walltime_h to calculate mean_s_per_step for '{system_auto}'."
                )
                average_per_step = (
                    current_input_json["job_walltime_h"][system_auto_index] * 3600
                ) / exploration_json["systems_auto"][system_auto]["nb_steps"]
            else:
                arcann_logger.error(
                    f"Missing input job_walltime_h for '{system_auto}', set to the default to calculcate mean_s_per_step."
                )
                average_per_step = (
                    3600.0 / exploration_json["systems_auto"][system_auto]["nb_steps"]
                )

            exploration_json["systems_auto"][system_auto][
                "mean_s_per_step"
            ] = average_per_step
            for timings_key in ["median_s_per_step", "stdeviation_s_per_step"]:
                exploration_json["systems_auto"][system_auto][timings_key] = 0
            del timings_key
        else:
            exploration_json["systems_auto"][system_auto]["mean_s_per_step"] = (
                np.average(average_per_step)
            )
            exploration_json["systems_auto"][system_auto]["median_s_per_step"] = (
                np.median(average_per_step)
            )
            exploration_json["systems_auto"][system_auto]["stdeviation_s_per_step"] = (
                np.std(average_per_step)
            )

        del timings, average_per_step, system_count

    del system_auto, it_nnp, it_number

    resubmitted_count = 0
    for exploration_type, local_paths in to_resume.items():
        resubmitted_count += resubmit_from_checkpoints(
            current_path, exploration_type, local_paths
        )
    if running_count or to_resume:
        arcann_logger.warning(
            f"'{running_count}' trajectories still queued/running, '{resubmitted_count}' resubmitted from checkpoints"
            f" (of '{sum(len(_) for _ in to_resume.values())}' to resume)."
        )
        arcann_logger.warning(f"Run exploration check again once they finish.")

    if failed_explorations_list:
        string_list_to_textfile(
            (current_path / "failed_explorations.txt"),
            failed_explorations_list,
            read_only=True,
        )
        arcann_logger.critical(
            f"Failed explorations are listed in 'failed_explorations.txt'."
        )

    arcann_logger.info(f"-" * 88)
    # Update the booleans in the exploration JSON
    if (completed_count + skipped_count + forced_count) == (
        exploration_json["nnp_count"]
        * sum(
            [
                exploration_json["systems_auto"][_]["traj_count"]
                for _ in exploration_json["systems_auto"]
            ]
        )
    ):
        exploration_json["is_checked"] = True

    # Dump the JSON files (exploration JSON)
    write_json_file(
        exploration_json,
        (control_path / f"exploration_{padded_curr_iter}.json"),
        read_only=True,
    )
    backup_and_overwrite_json_file(
        current_input_json, (current_path / "used_input.json"), read_only=True
    )

    # End
    arcann_logger.info(f"-" * 88)
    if (completed_count + skipped_count + forced_count) != (
        exploration_json["nnp_count"]
        * sum(
            [
                exploration_json["systems_auto"][_]["traj_count"]
                for _ in exploration_json["systems_auto"]
            ]
        )
    ):
        arcann_logger.error(
            f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a failure!"
        )
        arcann_logger.error(f"Please check manually before relaunching this step.")
        arcann_logger.error(
            f"Or create files named 'skip' or 'force' to skip or force."
        )
        arcann_logger.error(f"Aborting...")
        return 1

    del completed_count

    if (skipped_count + forced_count) != 0:
        arcann_logger.warning(f"'{skipped_count}' systems were skipped.")
        arcann_logger.warning(f"'{forced_count}' systems were forced.")
    arcann_logger.info(
        f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a success!"
    )
    del skipped_count, forced_count

    # Cleaning
    del control_path
    del main_json
    del curr_iter, padded_curr_iter
    del exploration_json
    del training_path, current_path

    arcann_logger.debug(f"LOCAL")
    arcann_logger.debug(f"{locals()}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4:
        main(
            "exploration",
            "check",
            Path(sys.argv[1]),
            fake_machine=sys.argv[2],
            user_input_json_filename=sys.argv[3],
        )
    else:
        pass
