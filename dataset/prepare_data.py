import os, csv, glob, random

def find_root(base):
    for d, subdirs, _ in os.walk(base):
        if "train.X1" in subdirs:
            return d
    raise FileNotFoundError("Không thấy train.X1 trong " + base)

def list_split(root, pattern):
    classes = {}
    for class_dir in glob.glob(os.path.join(root, pattern, "n*")):
        files = glob.glob(os.path.join(class_dir, "*.JPEG"))
        classes[os.path.basename(class_dir)] = sorted(os.path.relpath(f, root) for f in files)
    return classes

def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)

def main(base="/kaggle/input", out="/kaggle/working/splits"):
    root = find_root(base)
    train, val = list_split(root, "train.X*"), list_split(root, "val.X")
    wnids = sorted(train)
    assert len(wnids) == 100 and sorted(val) == wnids, "Số lớp không khớp"
    counts = [len(train[w]) for w in wnids]
    print("root:", root)
    print("train:", sum(counts), "| mỗi lớp:", min(counts), "-", max(counts))
    print("val:", sum(len(v) for v in val.values()))

    os.makedirs(out, exist_ok=True)
    rows = {}
    add = lambda name, files, y: rows.setdefault(name, []).extend((p, y) for p in files)
    for y, w in enumerate(wnids):
        pool = train[w][:]
        random.Random(0).shuffle(pool)
        dev, rest = pool[:50], pool[50:]
        add("train_all", train[w], y)
        add("val", val[w], y)
        add("dev", dev, y)
        add("train_100", rest, y)
        for seed in (1, 2, 3):
            r = rest[:]
            random.Random(seed).shuffle(r)
            add(f"train_10_seed{seed}", r[:130], y)
            add(f"train_1_seed{seed}", r[:13], y)
    for name, data in rows.items():
        save(os.path.join(out, name + ".csv"), data)
    save(os.path.join(out, "classes.csv"), [(w, y) for y, w in enumerate(wnids)])
    print("Đã lưu vào", out)

if __name__ == "__main__":
    main()
