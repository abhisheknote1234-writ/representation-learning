import os
import shutil
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parent.parent
    src_dir = base_dir / "archive" / "ROD-Dataset" / "dataset"
    dest_dir = base_dir / "data" / "ROD"

    print(f"Base Directory: {base_dir}")
    print(f"Source Directory: {src_dir}")
    print(f"Destination Directory: {dest_dir}")

    if not src_dir.exists():
        print(f"Error: Source directory {src_dir} does not exist. Please check if the archive is extracted.")
        return

    # Create destination parent directory if needed
    dest_dir.mkdir(parents=True, exist_ok=True)

    # List of files/folders to move
    items_to_move = ["train", "valid", "test", "class_distribution.csv", "images_manifest.csv", "rename_map.csv"]

    for item in items_to_move:
        src_item = src_dir / item
        dest_item = dest_dir / item

        if src_item.exists():
            if dest_item.exists():
                print(f"Destination {dest_item} already exists, skipping move.")
            else:
                print(f"Moving {src_item} to {dest_item}...")
                shutil.move(str(src_item), str(dest_item))
        else:
            print(f"Warning: {src_item} does not exist.")

    # Create new corrected data.yaml
    yaml_content = """train: train/images
val: valid/images
test: test/images

nc: 25
names: ['Bike', 'Building', 'Car', 'Person', 'Stairs', 'Traffic sign', 'Electrical Pole', 'Road', 'Motorcycle', 'Dustbin', 'Dog', 'Manhole', 'Tree','Guard rail','Pedestrian crosswalk','Truck','Bus','Bench', 'Traffic Cone', 'Fire hydrant', 'Teraffic Barrel', 'Plant Pot', 'Electrical Box', 'Chair', 'Bicycle Rack']
"""

    yaml_path = dest_dir / "data.yaml"
    print(f"Writing corrected data.yaml to {yaml_path}...")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print("Dataset setup completed successfully!")

if __name__ == "__main__":
    main()
