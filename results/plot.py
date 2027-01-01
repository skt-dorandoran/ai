"""training_curve.csv로 학습 곡선 그림을 만든다.  python results/plot.py → docs/learning-curve.svg"""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = [("dev2_cer", "dev2 (대본 02-04)", "#257de0"), ("dev_cer", "dev (대본 04)", "#f47230"), ("general_cer", "일반 음성", "#00b894")]
W, H, LEFT, RIGHT, TOP, BOTTOM = 760, 400, 52, 170, 64, 48
X = lambda step: LEFT + step / 2400 * (W - LEFT - RIGHT)
Y = lambda cer: H - BOTTOM - cer / 30 * (H - TOP - BOTTOM)

with open(f"{HERE}/training_curve.csv", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["setting"] == "frozen"]
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, sans-serif" font-size="12" fill="#666666" role="img" aria-label="학습 스텝별 글자 오류율">',
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
       '<text x="16" y="26" font-size="15" font-weight="600" fill="#191919">학습 스텝별 글자 오류율 (frozen, 빔 없음)</text>',
       '<text x="16" y="46">CER %, 낮을수록 좋음. 학습한 가중치를 섞지 않고 잰 값</text>']
for v in range(0, 31, 10):
    out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e6e6e6"/><text x="{LEFT - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>')
for s in range(0, 2401, 600):
    out.append(f'<text x="{X(s):.1f}" y="{H - BOTTOM + 20}" text-anchor="middle">{s:,}</text>')
out.append(f'<text x="{(LEFT + W - RIGHT) / 2}" y="{H - 8}" text-anchor="middle">스텝</text>')
for key, name, color in SERIES:
    points = [(X(int(r["step"])), Y(float(r[key]))) for r in rows]
    out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
    out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="2"/>' for x, y in points]
    x, y = points[-1]
    out.append(f'<text x="{points[0][0] + 6:.1f}" y="{points[0][1] - 9:.1f}">{float(rows[0][key]):.1f}</text>')
    out.append(f'<text x="{x + 12:.1f}" y="{y - 2:.1f}" fill="#191919">{name}</text><text x="{x + 12:.1f}" y="{y + 13:.1f}">{float(rows[-1][key]):.1f}</text>')
with open(f"{HERE}/../docs/learning-curve.svg", "w", encoding="utf-8") as f:
    f.write("\n".join(out + ["</svg>"]) + "\n")
