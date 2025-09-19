from PIL import Image
import glob

def create_gif_from_pngs(output_path, png_pattern='/u/wchen11/BALROG/results/test/2025-08-09_00-50-58_cot_gpt-4.1-mini/babaisai/env/two_room-maybe_break_stop-goto_win/good/step_*.png', duration=100):
    # Get sorted list of png files matching the pattern
    files = sorted(glob.glob(png_pattern))
    if not files:
        print("No files found matching the pattern.")
        return

    # Open images and collect them
    images = [Image.open(f) for f in files]

    # Save as GIF
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,  # duration between frames in milliseconds
        loop=0  # loop forever
    )
    print(f"GIF saved as {output_path}")

if __name__ == "__main__":
    create_gif_from_pngs("output.gif", png_pattern="/u/wchen11/BALROG/results/test/2025-08-09_01-17-34_cot_gpt-4.1-mini/babyai/BabyAI-MixedTrainLocal-v0/open/good/step_*.png", duration=300)
