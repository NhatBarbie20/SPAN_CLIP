# usage: python parse_c3.py <c3jobs dir or .out files...>
# Avg = mean over steps of top-1 accuracy on all classes seen so far ("CNN top1 curve", base.py _evaluate -> grouped["total"]),
# Last = final step. Same definition as our runs (mean of per-step seen-class accuracy; last step).
import sys, os, re, ast, glob
files = []
for a in sys.argv[1:] or ["."]:
    files += sorted(glob.glob(os.path.join(a, "*.out"))) if os.path.isdir(a) else [a]
print("%-34s %6s %7s %7s %s" % ("run", "steps", "Avg", "Last", "backbone"))
for f in files:
    s = open(f, errors="replace").read()
    curves = re.findall(r"CNN top1 curve: (\[[^\]]*\])", s)
    nt = re.search(r"Training class stages: (\[[^\]]*\])", s)
    nt = len(ast.literal_eval(nt.group(1))) if nt else None
    bb = "openai" if "[ours] backbone: open_clip ViT-B-16 pretrained=openai, mlp act=QuickGELU" in s else "NOT-VERIFIED"
    if not curves:
        print("%-34s %6s %7s %7s %s" % (os.path.basename(f)[:-4], "0/%s" % nt, "-", "-", bb)); continue
    c = ast.literal_eval(curves[-1])
    done = "" if len(c) == nt else " (running)"
    print("%-34s %6s %7.2f %7.2f %s%s" % (os.path.basename(f)[:-4], "%d/%s" % (len(c), nt), sum(c) / len(c), c[-1], bb, done))
