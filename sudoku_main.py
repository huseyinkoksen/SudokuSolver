import cv2
import os
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import argparse

import sudoku_utils as sutils
from sudoku_solver_class import SudokuSolver
import tkinter as tk
from tkinter import filedialog


def get_image_path():
    root = tk.Tk()
    root.withdraw()  # Pencereyi gÃ¶sterme
    file_path = filedialog.askopenfilename(title="Select Sudoku Image", filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
    return file_path


def visualize_sudoku_solution(board, step):
    image = np.zeros((450, 450, 3), dtype=np.uint8)
    cell_width = image.shape[1] // 9
    cell_height = image.shape[0] // 9

    # Draw the original Sudoku board
    for i in range(9):
        for j in range(9):
            if board[i][j] != 0:
                text = str(board[i][j])
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1
                font_thickness = 2
                text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
                text_x = j * cell_width + (cell_width - text_size[0]) // 2
                text_y = (i + 1) * cell_height - (cell_height - text_size[1]) // 2
                cv2.putText(image, text, (text_x, text_y), font, font_scale, (255, 255, 255), font_thickness)

    # Highlight the current step on the Sudoku board
    if step is not None:
        step_row, step_col, step_val = step
        text = str(step_val)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2
        font_thickness = 3
        text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
        text_x = step_col * cell_width + (cell_width - text_size[0]) // 2
        text_y = (step_row + 1) * cell_height - (cell_height - text_size[1]) // 2
        cv2.putText(image, text, (text_x, text_y), font, font_scale, (0, 255, 0), font_thickness)

    for i in range(10):
        line_thickness = 3 if i % 3 == 0 else 1
        cv2.line(image, (i * cell_width, 0), (i * cell_width, image.shape[0]), (255, 255, 255), line_thickness)
        cv2.line(image, (0, i * cell_height), (image.shape[1], i * cell_height), (255, 255, 255), line_thickness)

    cv2.imshow("Sudoku Solution", image)
    cv2.waitKey(500)
    cv2.destroyAllWindows()


def solve_sudoku_puzzle(args):
    img_fpath = args['img_fpath']
    model_fpath = args['model_fpath']

    # Check for valid filepath because cv2.imread fails silently
    if not os.path.exists(img_fpath):
        raise FileNotFoundError(f"File not found: '{img_fpath}'")
    # Load image, change color space from BGR to RGB, and resize
    img = cv2.imread(img_fpath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = sutils.resize_and_maintain_aspect_ratio(input_image=img, new_width=1000)

    # Plot the original image
    fig, ax = plt.subplots()
    ax.imshow(img)
    ax.axis('off')
    plt.tight_layout()
    plt.show(block=False)

    # Load the trained model and make prediction
    loaded_model = tf.keras.models.load_model(model_fpath)

    # Locate grid cells in image
    cells, M, board_image = sutils.get_valid_cells_from_image(img)

    # Get the 2D array of the puzzle grid to be passed to the solver
    grid_array = sutils.get_predicted_sudoku_grid(loaded_model, cells)

    # Create an instance of SudokuSolver and try to solve the puzzle
    solver = SudokuSolver(board=grid_array)
    solver.solve()

    # If there are no zeros left, the puzzle is solved. Display annotated image
    if not np.any(solver.board == 0):
        print("Success - sudoku solved!")
        # Show each step of the solution
        for step in solver.solution_steps:
            visualize_sudoku_solution(solver.board, step)
    else:
        print("Could not solve the puzzle. Check for misclassified digits.\n")

    # Print the board whether or not it's solved
    solver.print_board()


if __name__ == "__main__":
    # Construct an argument parser and parse the arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_fpath", type=str, help="Path to sudoku image file")
    ap.add_argument("--model_fpath", default="models/model.keras", type=str,
                    help="Path to saved Keras CNN model")
    args = vars(ap.parse_args())

    # Check if img_fpath is not provided through command line
    if args['img_fpath'] is None:
        # Get image path using file dialog
        args['img_fpath'] = get_image_path()
    solve_sudoku_puzzle(args)
    plt.show()
