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

# Local imports
from arcann_training.common.check import validate_step_folder
from arcann_training.common.json import load_json_file, write_json_file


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
    if not training_json["is_freeze_launched"]:
        arcann_logger.error(f"Lock found. Please execute 'training freeze' first.")
        arcann_logger.error(f"Aborting...")
        return 1

    is_mace = main_json.get("mlip_engine", "deepmd") == "mace"

    completed_count = 0
    for nnp in range(1, main_json["nnp_count"] + 1):
        local_path = current_path / f"{nnp}"
        if is_mace:
            # training/freeze.py's MACE branch writes the deployed model to
            # NNP/, not a graph_*.pb in the per-NNP folder.
            frozen_file = (
                training_path
                / "NNP"
                / f"mace_{nnp}_{padded_curr_iter}.model-mliap_lammps.pt"
            )
        else:
            frozen_file = local_path / f"graph_{nnp}_{padded_curr_iter}.pb"
        if frozen_file.is_file():
            completed_count += 1
        else:
            arcann_logger.critical(f"DP Freeze - '{nnp}' not finished/failed.")
        del local_path, frozen_file
    del nnp
    arcann_logger.debug(f"completed_count: {completed_count}")

    force_frozen = completed_count == main_json["nnp_count"]

    # Centroid (electron-position) model: part of hydrated_electron_mode.
    # When on, training/launch.py rsynced the trained
    # NNP/centroid_<iter>.model and exploration/prepare.py symlinks it as
    # _R_CENTROID_MODEL_, so require it here too.
    centroid_ok = True
    if is_mace and main_json.get("hydrated_electron_mode", False):
        centroid_model = (
            training_path / "NNP" / f"centroid_{padded_curr_iter}.model"
        )
        centroid_ok = centroid_model.is_file()
        for member in range(1, training_json.get("centroid_nb_models", 1) + 1):
            member_model = (
                training_path / "NNP" / f"centroid_{member}_{padded_curr_iter}.model"
            )
            if not member_model.is_file():
                arcann_logger.critical(f"MACE Centroid - {member_model} missing.")
                centroid_ok = False
        if not centroid_ok:
            arcann_logger.critical(
                f"MACE Centroid - {centroid_model} missing (run 'training check' "
                f"and wait for the centroid job)."
            )

    arcann_logger.info(f"-" * 88)
    # Update the boolean in the training JSON
    if force_frozen and centroid_ok:
        training_json["is_frozen"] = True

    # Dump the JSON (training JSON)
    write_json_file(
        training_json,
        (control_path / f"training_{padded_curr_iter}.json"),
        read_only=True,
    )

    # End
    arcann_logger.info(f"-" * 88)
    if force_frozen and centroid_ok:
        arcann_logger.info(
            f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a success!"
        )
    else:
        arcann_logger.error(
            f"Step: {current_step.capitalize()} - Phase: {current_phase.capitalize()} is a failure!"
        )
        arcann_logger.error(f"Some DP Freeze did not finished correctly.")
        arcann_logger.error(f"Please check manually before relaunching this step.")
        arcann_logger.error(f"Aborting...")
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
            "check_freeze",
            Path(sys.argv[1]),
            fake_machine=sys.argv[2],
            user_input_json_filename=sys.argv[3],
        )
    else:
        pass
