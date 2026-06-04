from pathlib import Path

folder = Path("")#use your image and gt path


files = sorted([p for p in folder.glob("*.png")], key=lambda p: p.name)



temp_files = []
for i, p in enumerate(files):
    tmp = folder / f"__tmp_{i:04d}.png"
    p.rename(tmp)
    temp_files.append(tmp)

for i, p in enumerate(temp_files):
    new_name = folder / f"{i:04d}.png"
    p.rename(new_name)

print("ok ")

