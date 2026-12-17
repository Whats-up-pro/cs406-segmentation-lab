"""Build the four-model comparison from measured costs and matched per-image scores."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.audit_data import file_sha256


RESULTS = Path(__file__).resolve().parents[1] / 'results'
OUT = RESULTS / 'architecture-comparison'
NAMES = {'ege_unet': 'EGE-UNet', 'compact_unet': 'Compact U-Net',
         'unet2015': 'U-Net 2015', 'transunet': 'TransUNet R50–ViT-B/16'}
ARCHIVED = {'compact_unet': 'bce_dice_aug_s406', 'transunet': 'transunet'}
SCORES = ('dice', 'iou', 'boundary_f1')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_csv(path, fingerprint):
    if file_sha256(path) != fingerprint:
        raise ValueError(f'CSV fingerprint mismatch: {path}')
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def matched_results(dataset, count):
    folder = RESULTS / 'completion' / f'evaluation-{dataset}'
    archive = load_json(folder / 'summary.json')
    archived_csv = checked_csv(folder / 'per_image.csv', archive['output_sha256']['per_image.csv'])
    ids = sorted(r['id'] for r in archive['input_inventory'])
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f'Unexpected benchmark size for {dataset}')
    groups = {}
    methods = {}
    for model in NAMES:
        if model in ARCHIVED:
            key = ARCHIVED[model]
            rows = [r for r in archived_csv if r['method'] == key]
            expected = archive['methods'][key]['macro']['mean']
            groups.update({r['id']: r['encounter'] or r['id'] for r in rows})
        else:
            directory = OUT / model / 'evaluation'
            evaluation = load_json(directory / 'metrics.json')
            stats = evaluation['datasets'][dataset]
            selection = load_json(OUT / model / 'frozen-selection.json')
            if (evaluation['checkpoint_sha256'] != selection['checkpoint_sha256'] or
                    stats['reference_manifest_sha256'] != file_sha256(folder / 'summary.json')):
                raise ValueError(f'{model} used a different checkpoint or reference inventory.')
            rows = checked_csv(directory / f'{dataset}.csv', stats['per_image_sha256'])
            expected = stats['macro']
        rows.sort(key=lambda r: r['id'])
        if [r['id'] for r in rows] != ids:
            raise ValueError(f'Unmatched identifiers for {model}, {dataset}')
        scores = {metric: mean(float(row[metric]) for row in rows) for metric in SCORES}
        if not all(np.isclose(scores[k], expected[k], atol=1e-12, rtol=0) for k in SCORES):
            raise ValueError(f'Per-image and published macro scores disagree for {model}')
        thresholds = {float(r['threshold']) for r in rows}
        if len(thresholds) != 1:
            raise ValueError(f'Mixed thresholds for {model}')
        methods[model] = dict(**scores, threshold=thresholds.pop(),
                              per_image=np.array([float(r['dice']) for r in rows]))
    # Resample matched differences by filename encounter locally, by image on ISIC.
    labels, clusters = np.unique([groups[i] for i in ids], return_inverse=True)
    sizes = np.bincount(clusters)
    draws = np.random.default_rng(406).integers(len(labels), size=(2000, len(labels)))
    comparison = methods['compact_unet']['per_image']
    for result in methods.values():
        diff = result['per_image'] - comparison
        sums = np.bincount(clusters, weights=diff)
        means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        result.update(delta_dice=diff.mean(), ci95_low=np.quantile(means, .025),
                      ci95_high=np.quantile(means, .975))
    return methods, len(labels)


def number(value, digits=0):
    return f'{value:,.{digits}f}'.translate(str.maketrans(',.', '.,'))


def write_chart(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = ['EGE-UNet', 'Compact U-Net', 'U-Net 2015', 'TransUNet']
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={'width_ratios': [1, 1, 1.35]})
    fig.subplots_adjust(left=.12, right=.975, wspace=.22, bottom=.22, top=.76)
    y = np.arange(len(rows))
    for ax in axes:
        ax.set_ylim(3.6, -.6)
        ax.set_yticks(y)
        ax.tick_params(axis='both', length=0, pad=6)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#bec6ca')
        ax.grid(axis='x', color='#e3e7e8', zorder=0)
    axes[0].set_yticklabels(labels)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    for ax, key, title, divisor in [(axes[0], 'parameters', 'Số tham số (triệu)', 1e6),
                                   (axes[1], 'common_gflops', 'GFLOPs / ảnh', 1)]:
        values = [r[key]/divisor for r in rows]
        ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=12)
        ax.set_xscale('log')
        ax.set_xlim(.028, 700)
        ax.set_xticks([.1, 1, 10, 100], ['0,1', '1', '10', '100'])
        ax.set_xlabel('Thang logarit', fontsize=9)
        ax.plot(values, y, 'o', color='#355a79', zorder=2)
        for level, value in enumerate(values):
            label = number(value, 3 if value < 1 else 2)
            ax.annotate(label, (value, level), xytext=(6, 4), textcoords='offset points', fontsize=9)
    ax = axes[2]
    ax.set_title('Dice trung bình (%)', loc='left', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    for name, label, color, offset, marker in [('local', 'Nội bộ (295)', '#00575c', -.14, 'o'),
                                              ('isic', 'ISIC (100)', '#ac4f25', .14, 'D')]:
        values = [100*r[name+'_dice'] for r in rows]
        ax.scatter(values, y+offset, color=color, marker=marker, s=29, label=label, zorder=2)
        for level, value in enumerate(values):
            ax.annotate(number(value, 1), (value, level+offset), xytext=(6, -3),
                        textcoords='offset points', color=color, fontsize=9)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=2, frameon=False, fontsize=9)
    fig.suptitle('Chi phí suy luận và chất lượng phân đoạn', x=.12, y=.98, ha='left',
                 fontsize=17, fontweight='bold')
    fig.text(.12, .025, 'Chi phí cho vùng dự đoán 224 × 224, batch 1. Dice đo ở cấu hình suy luận thực tế của từng mô hình.',
             fontsize=9, color='#4a565b')
    fig.savefig(OUT / 'so-sanh-kien-truc.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    profile = load_json(OUT / 'profile.json')
    hardware = profile['device'].upper()
    common = {r['model']: r for r in profile['rows'] if r['field_hw'] == 224}
    native = {r['model']: r for r in profile['rows'] if r['native_field']}
    rows = []
    for model in NAMES:
        cost, actual = common[model], native[model]
        rows.append(dict(model=model, parameters=cost['parameters'], common_field=224,
                         common_input=cost['network_input_hw'], common_macs=cost['macs'],
                         common_flops=cost['flops'], common_gmac=cost['gmac'],
                         common_gflops=cost['gflops'], common_ms=cost['median_ms'],
                         native_field=actual['field_hw'], native_input=actual['network_input_hw'],
                         native_flops=actual['flops'], native_gflops=actual['gflops'],
                         native_ms=actual['median_ms']))
    groups = {}
    for dataset, count in [('local', 295), ('isic', 100)]:
        metrics, groups[dataset] = matched_results(dataset, count)
        for row in rows:
            result = metrics[row['model']]
            row.update({f'{dataset}_{key}': value for key, value in result.items() if key != 'per_image'})
            if row['local_threshold'] != result['threshold']:
                raise ValueError(f'Threshold changed between test sets for {row["model"]}')
    local_winner = max(rows, key=lambda r: r['local_dice'])
    external_winner = max(rows, key=lambda r: r['isic_dice'])
    ege, compact = rows[:2]
    with (OUT / 'comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_chart(rows)
    md = ['# So sánh bốn mô hình phân đoạn', '',
          f'**{NAMES[local_winner["model"]]} đạt Dice cao nhất trên tập nội bộ '
          f'({number(100*local_winner["local_dice"], 2)}%).** Trên ISIC, '
          f'{NAMES[external_winner["model"]]} dẫn đầu với {number(100*external_winner["isic_dice"], 2)}%. '
          f'EGE-UNet dùng {number(100*ege["parameters"]/compact["parameters"], 1)}% số tham số và '
          f'{number(100*ege["common_gflops"]/compact["common_gflops"], 1)}% số phép tính của Compact U-Net. '
          f'Dice nội bộ của hai mô hình lần lượt là {number(100*ege["local_dice"], 2)}% '
          f'và {number(100*compact["local_dice"], 2)}%.', '',
          '![Chi phí suy luận và Dice trên hai bộ ảnh](so-sanh-kien-truc.png)', '',
          '## Chi phí để tạo cùng mặt nạ 224 × 224', '',
          f'| Mô hình | Tham số | Cạnh đầu vào mạng | GMAC/ảnh | GFLOPs/ảnh | {hardware} (ms/ảnh) |',
          '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        md.append(f"| {NAMES[r['model']]} | {number(r['parameters'])} | {r['common_input']} | "
                  f"{number(r['common_gmac'], 3)} | {number(r['common_gflops'], 3)} | {number(r['common_ms'], 2)} |")
    md += ['', 'Một MAC gồm một phép nhân và một phép cộng. 1 GFLOP = 10⁹ phép tính. '
           'Bộ đếm PyTorch tính tích chập, tích chập chuyển vị, lớp tuyến tính và các tích ma trận attention. '
           'Các thao tác theo phần tử, chuẩn hóa, pooling và nội suy nằm ngoài số FLOPs. '
           f'Thời gian đo bao gồm toàn bộ forward từ tensor đến logits ở FP32, batch 1, trên {hardware} '
           f'{profile["device_details"]}, {profile["threads"]} luồng. Số liệu trong bảng là trung vị của '
           f'{profile["repeats"]} lượt sau {profile["warmup"]} lượt khởi động.', '']
    raw = profile['raw_valid_tiles'][0]
    md += [f'U-Net 2015 dùng tích chập valid và cắt skip connection. Nếu đưa trực tiếp tensor '
           f'{raw["input_hw"]} × {raw["input_hw"]} vào mạng, đầu ra chỉ còn {raw["output_hw"]} × {raw["output_hw"]} '
           f'và chi phí là {number(raw["gflops"], 3)} GFLOPs. Để phủ đủ mặt nạ 224 × 224, '
           'đồ án đệm phản chiếu thành 412 × 412, mạng trả 228 × 228 rồi cắt tâm về 224 × 224.', '',
           '## Chất lượng trên ảnh đã gán nhãn', '',
           '| Mô hình | Ngưỡng | Dice nội bộ | IoU nội bộ | F1 biên nội bộ | Dice ISIC | IoU ISIC | F1 biên ISIC |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        scores = ' | '.join(number(100*r[f'{d}_{k}'], 2) for d in ('local','isic') for k in SCORES)
        md.append(f"| {NAMES[r['model']]} | {number(r['local_threshold'], 2)} | {scores} |")
    md += ['', 'Tất cả điểm ở thang %. Mỗi ảnh có trọng số bằng nhau. Tập nội bộ có 295 ảnh, tập ISIC 2018 '
           'có 100 ảnh. Mặt nạ tham chiếu dùng đa số tuyệt đối ở 256 × 256. Dice và IoU đo độ chồng lấp vùng, '
           'F1 biên đo độ khớp đường viền trong dung sai 2 pixel.', '',
           '### Vì sao đồ án dùng Compact U-Net?', '']
    scratch_best = max((r for r in rows if r['model'] != 'transunet'), key=lambda r: r['local_dice'])
    original = next(r for r in rows if r['model'] == 'unet2015')
    md += [f'Trong ba mạng huấn luyện từ đầu bằng cùng bộ ảnh và số epoch, {NAMES[scratch_best["model"]]} '
           f'đạt Dice nội bộ cao nhất ({number(100*scratch_best["local_dice"], 2)}%). '
           f'Khi đổi từ EGE-UNet sang Compact U-Net, chênh lệch Dice (Compact trừ EGE) là '
           f'{number(100*(compact["local_dice"]-ege["local_dice"]), 2)} điểm phần trăm trên tập nội bộ '
           f'và {number(100*(compact["isic_dice"]-ege["isic_dice"]), 2)} điểm trên ISIC. '
           f'Để có kết quả đó, Compact dùng gấp {number(compact["common_gflops"]/ege["common_gflops"], 1)} '
           'lần số phép tính của EGE khi cùng phủ mặt nạ 224 × 224.', '',
           f'So với U-Net 2015, Compact giảm số tham số khoảng '
           f'{number(original["parameters"]/compact["parameters"], 1)} lần và số phép tính khoảng '
           f'{number(original["common_gflops"]/compact["common_gflops"], 1)} lần cho cùng vùng dự đoán. '
           f'Dice nội bộ của U-Net 2015 sau lượt huấn luyện này là {number(100*original["local_dice"], 2)}%.', '',
           '## Chi phí ở độ phân giải dùng để chấm điểm', '',
           f'| Mô hình | Cạnh vùng dự đoán | Cạnh đầu vào mạng | GFLOPs/ảnh | {hardware} (ms/ảnh) |',
           '|---|---:|---:|---:|---:|']
    for r in rows:
        md.append(f"| {NAMES[r['model']]} | {r['native_field']} | {r['native_input']} | "
                  f"{number(r['native_gflops'], 3)} | {number(r['native_ms'], 2)} |")
    md += ['', f'Ở 128 × 128, Compact U-Net mất {number(compact["native_ms"], 2)} ms/ảnh và '
           f'EGE-UNet mất {number(ege["native_ms"], 2)} ms/ảnh trong phép đo này. '
           'GFLOPs đo khối lượng phép tính. Độ trễ còn phụ thuộc vào kernel, truy cập bộ nhớ và kích thước tensor.', '',
           '## Dice thay đổi bao nhiêu so với Compact U-Net?', '',
           '| Mô hình | Nội bộ, điểm % [KTC 95%] | ISIC, điểm % [KTC 95%] |', '|---|---:|---:|']
    for r in rows:
        if r['model'] != 'compact_unet':
            cells = [f"{number(100*r[d+'_delta_dice'], 2)} [{number(100*r[d+'_ci95_low'], 2)} đến "
                     f"{number(100*r[d+'_ci95_high'], 2)}]" for d in ('local', 'isic')]
            md.append(f"| {NAMES[r['model']]} | {' | '.join(cells)} |")
    md += ['', f'Bootstrap ghép cặp trên cùng ảnh, 2.000 lần lấy mẫu, seed 406. Với tập nội bộ, lấy mẫu '
           f'theo {groups["local"]} nhóm ENC từ tên file. Với ISIC, lấy mẫu theo {groups["isic"]} ảnh. '
           'Khoảng này mô tả biến thiên theo mẫu đánh giá. Mỗi mô hình huấn luyện mới chỉ chạy một seed.', '',
           '## Điều kiện thực nghiệm', '',
           'Compact U-Net, EGE-UNet và U-Net 2015 học từ đầu trên cùng 2.179 ảnh train, '
           'chọn epoch và ngưỡng trên 157 ảnh validation. Cả ba chạy 20 epoch, seed 406, batch hiệu dụng 16, '
           'AdamW, cùng phép tăng cường dữ liệu và BCE + soft Dice. EGE-UNet có thêm loss từ năm đầu ra phụ. '
           'Compact U-Net và EGE-UNet dùng CPU FP32. U-Net 2015 dùng CUDA AMP FP16, '
           'tích lũy gradient từ microbatch 2. Cấu hình U-Net 2015 nhận RGB và trả một logit nhị phân.', '']
    history = load_json(OUT / 'unet2015/history.json')
    continuation = OUT / 'unet2015/continuation.json'
    for epoch in history:
        retries = epoch.get('fp32_retries', [])
        if retries:
            detail = (f'Ở epoch {epoch["epoch"]} của U-Net 2015, {len(retries)} microbatch cho loss không hữu hạn '
                      'ở FP16 và được tính lại bằng FP32. [Lịch sử huấn luyện](unet2015/history.json)')
            if continuation.is_file():
                detail += ' · [Bản ghi khôi phục](unet2015/continuation.json)'
            md += [detail, '']
    md += [
           'Điểm Compact U-Net lấy từ lần chạy BCE + Dice + augmentation, seed 406 đã lưu trong đồ án. '
           'TransUNet dùng checkpoint R50–ViT-B/16 được cung cấp, ngưỡng 0,5. Lịch sử huấn luyện của '
           'checkpoint chưa được xác minh, nên chênh lệch với ba mạng học từ đầu còn bao gồm ảnh hưởng của trọng số ban đầu.', '',
           'Kết quả có thể đối chiếu theo từng ảnh. '
           '[EGE-UNet](ege_unet/evaluation/metrics.json) · [U-Net 2015](unet2015/evaluation/metrics.json) · '
           '[Kết quả nội bộ đã lưu](../completion/evaluation-local/summary.json) · '
           '[Kết quả ISIC đã lưu](../completion/evaluation-isic/summary.json) · '
           '[Số đếm và thời gian từng lượt](profile.json) · [Bảng số liệu](comparison.csv)', '',
           'Nguồn kiến trúc. [U-Net 2015](https://arxiv.org/abs/1505.04597) · '
           '[EGE-UNet](https://arxiv.org/abs/2307.08473) · [Mã tham chiếu của tác giả EGE-UNet](https://github.com/JCruan519/EGE-UNet).']
    (OUT / 'so-sanh-kien-truc.md').write_text('\n'.join(md)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
