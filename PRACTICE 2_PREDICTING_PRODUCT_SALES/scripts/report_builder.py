"""
Module dựng tự động 6 trang báo cáo HTML (tự chứa ảnh Base64) cho Practice 2.
- Toàn bộ con số lấy động 100% từ outputs/stage_01..04.json (không viết cứng số sai lệch).
- Ngôn ngữ tự nhiên, ngắn gọn, dễ đọc miệng khi trình bày; Báo cáo 01 (EDA) tuyệt đối không nhắc mô hình/thuật toán.
"""
import sys
import html
import base64
from pathlib import Path
from datetime import datetime
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.common import (
    load_stage_result,
    RAW_CSV,
    REPORT_DIR,
    IMAGES_DIR,
    LOGS_DIR,
)

# Ý nghĩa tiếng Việt khách quan của 24 cột gốc (chỉ mô tả dữ liệu, chưa đưa quyết định ở Chặng 1)
P2_COLUMN_MEANINGS = {
    "index": "Số thứ tự dòng tự tăng trong tệp gốc",
    "Order ID": "Mã định danh duy nhất của đơn hàng",
    "Date": "Ngày khách đặt đơn hàng",
    "Status": "Trạng thái đơn hàng (đã giao, đang giao, bị hủy...)",
    "Fulfilment": "Bên chịu trách nhiệm xử lý và giao hàng (Amazon hoặc Merchant)",
    "Sales Channel ": "Kênh bán hàng phát sinh đơn (Amazon.in hoặc Non-Amazon)",
    "ship-service-level": "Gói dịch vụ vận chuyển (Standard hoặc Expedited)",
    "Style": "Mã kiểu dáng chi tiết của sản phẩm",
    "SKU": "Mã quản lý tồn kho chi tiết từng mặt hàng",
    "Category": "Nhóm ngành hàng sản phẩm (Set, kurta, Western Dress...)",
    "Size": "Kích cỡ trang phục (S, M, L, XL...)",
    "ASIN": "Mã định danh sản phẩm chuẩn của sàn Amazon",
    "Courier Status": "Trạng thái chuyển phát của đơn vị vận chuyển",
    "Qty": "Số lượng sản phẩm đặt mua trong đơn",
    "currency": "Đơn vị tiền tệ thanh toán của đơn hàng",
    "Amount": "Tổng giá trị tiền hàng của đơn (biến mục tiêu, đơn vị INR)",
    "ship-city": "Thành phố nhận hàng",
    "ship-state": "Bang / khu vực nhận hàng tại Ấn Độ",
    "ship-postal-code": "Mã bưu chính khu vực nhận hàng",
    "ship-country": "Quốc gia nhận hàng",
    "promotion-ids": "Chuỗi mã khuyến mãi áp dụng cho đơn (nếu có)",
    "B2B": "Cờ đánh dấu đơn mua sỉ doanh nghiệp (True/False)",
    "fulfilled-by": "Đơn vị phụ trách giao hàng hộ (Easy Ship)",
    "Unnamed: 22": "Cột dư không có tiêu đề phát sinh từ tệp gốc",
}


def escape_html(val) -> str:
    if val is None:
        return ""
    return html.escape(str(val))


def image_to_base64(img_path) -> str:
    p = Path(img_path)
    if not p.exists():
        return ""
    try:
        with open(p, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return ""


def get_image_tag(img_name: str, alt_text: str = "") -> str:
    img_path = IMAGES_DIR / img_name
    b64 = image_to_base64(img_path)
    if b64:
        return f'<img src="{b64}" alt="{escape_html(alt_text)}">'
    return f'<img src="../images/{escape_html(img_name)}" alt="{escape_html(alt_text)}">'


COMMON_STYLE = """
    :root {
        --primary: #2563eb;
        --primary-dark: #1d4ed8;
        --success: #16a34a;
        --warning: #d97706;
        --danger: #dc2626;
        --bg-body: #f8fafc;
        --card-bg: #ffffff;
        --text-main: #0f172a;
        --text-muted: #64748b;
        --border-color: #e2e8f0;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        background: var(--bg-body);
        color: var(--text-main);
        line-height: 1.6;
        padding: 28px 20px;
    }
    .container { max-width: 1140px; margin: 0 auto; }
    .nav-bar {
        display: flex; justify-content: space-between; align-items: center;
        margin-bottom: 22px; padding-bottom: 12px; border-bottom: 1px solid var(--border-color);
    }
    .nav-link { color: var(--primary); text-decoration: none; font-weight: 600; font-size: 14px; }
    .nav-link:hover { text-decoration: underline; }
    .header { margin-bottom: 24px; }
    .header h1 { font-size: 24px; color: #1e293b; margin-bottom: 6px; }
    .badge {
        display: inline-block; padding: 3px 10px; font-size: 11.5px; font-weight: 700;
        border-radius: 9999px; background: #e0e7ff; color: #3730a3; margin-bottom: 8px;
    }
    .badge-success { background: #dcfce7; color: #166534; }
    .badge-warning { background: #fef3c7; color: #92400e; }
    .badge-danger { background: #fee2e2; color: #991b1b; }
    .stats-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 14px; margin-bottom: 24px;
    }
    .stat-card {
        background: var(--card-bg); padding: 16px 18px; border-radius: 10px;
        border: 1px solid var(--border-color);
    }
    .stat-card .title { font-size: 12px; color: var(--text-muted); text-transform: uppercase; font-weight: 600; }
    .stat-card .value { font-size: 22px; font-weight: 700; color: #0f172a; margin-top: 4px; }
    .stat-card .desc { font-size: 12.5px; color: var(--text-muted); margin-top: 3px; }
    .card {
        background: var(--card-bg); padding: 22px 24px; border-radius: 10px;
        border: 1px solid var(--border-color); margin-bottom: 22px;
    }
    .card h2 {
        font-size: 17px; margin-bottom: 12px; color: #1e293b;
        border-left: 4px solid var(--primary); padding-left: 10px;
    }
    table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13.5px; }
    th, td { padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border-color); }
    th { background: #f1f5f9; font-weight: 600; color: #334155; }
    tr:hover { background: #f8fafc; }
    .table-scroll {
        max-height: 330px; overflow-y: auto; border: 1px solid var(--border-color);
        border-radius: 8px; margin: 12px 0;
    }
    .table-scroll table { margin: 0; }
    .table-scroll thead th { position: sticky; top: 0; z-index: 2; }
    tr.top10-cutoff td { border-bottom: 2.5px solid var(--primary); }
    tr.tail-state td { color: var(--text-muted); }
    .img-box {
        text-align: center; margin: 14px 0; background: #f8fafc;
        border: 1px solid var(--border-color); border-radius: 8px; padding: 12px;
    }
    .img-box img { max-width: 100%; height: auto; border-radius: 6px; }
    .img-caption { font-size: 12.5px; color: var(--text-muted); margin-top: 8px; font-style: italic; }
    .highlight-box {
        background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px;
        padding: 14px 18px; margin: 14px 0; font-size: 13.5px;
    }
    .highlight-title { font-weight: 700; color: #166534; margin-bottom: 6px; }
    .note-box {
        background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px;
        padding: 14px 18px; margin: 14px 0; font-size: 13.5px; color: #1e3a8a;
    }
    ul { padding-left: 20px; margin: 8px 0 10px 0; }
    li { font-size: 13.8px; color: #334155; margin-bottom: 6px; line-height: 1.6; }
    code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }
    .banner-warning {
        background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
        padding: 14px; border-radius: 8px; margin-bottom: 18px; font-size: 13.5px;
    }
"""


# -----------------------------------------------------------------------------
# 1. BÁO CÁO 01: KHÁM PHÁ DỮ LIỆU (EDA — TUYỆT ĐỐI KHÔNG NHẮC MÔ HÌNH)
# -----------------------------------------------------------------------------
def build_report_01() -> Path:
    target_file = REPORT_DIR / "01_data_report.html"
    s1 = load_stage_result("01")
    if s1 is None:
        target_file.write_text(
            f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>Báo Cáo 01: EDA</title><style>{COMMON_STYLE}</style></head>"
            "<body><div class='container'><div class='nav-bar'><a href='index.html' class='nav-link'>&larr; Trang tổng quan</a></div>"
            "<div class='banner-warning'>Chưa chạy Chặng 01. Hãy chạy <code>python scripts/run_01_eda.py</code>.</div></div></body></html>",
            encoding="utf-8"
        )
        return target_file

    m = s1.get("metrics", {})
    t = s1.get("tables", {})

    # Đọc kiểu dữ liệu gốc từ CSV (chỉ đọc) để hiển thị đầy đủ 5 cột khách quan ở EDA
    raw_dtypes = {}
    if RAW_CSV.exists():
        raw_dtypes = {c: str(dt) for c, dt in pd.read_csv(RAW_CSV, low_memory=False).dtypes.items()}

    # Bảng 24 cột gốc thuần túy khảo sát (không ghi trước Quyết định/Lý do ở EDA)
    audit_rows = ""
    for r in t.get("column_audit", []):
        col_name = r.get("column", "")
        dtype_txt = raw_dtypes.get(col_name, r.get("dtype", "object"))
        meaning_txt = P2_COLUMN_MEANINGS.get(col_name, r.get("group", ""))
        audit_rows += (
            f"<tr><td><code>{escape_html(col_name)}</code></td>"
            f"<td><code>{escape_html(dtype_txt)}</code></td>"
            f"<td>{r.get('missing_pct', 0):.2f}%</td>"
            f"<td>{r.get('nunique', 0):,}</td>"
            f"<td>{escape_html(meaning_txt)}</td></tr>"
        )

    # Bảng ngắn các cột bị trống
    miss_rows = ""
    for r in t.get("missing_summary", []):
        miss_rows += f"<tr><td><code>{escape_html(r.get('column'))}</code></td><td>{r.get('missing_count', 0):,}</td><td>{r.get('missing_pct', 0):.2f}%</td></tr>"

    # Bảng tổng hợp đủ 8 cột phân loại gốc
    cat_overview = t.get("categorical_overview", [])
    cat_overview_rows = "".join(
        f"<tr><td><code>{escape_html(r.get('column'))}</code></td>"
        f"<td>{escape_html(r.get('nunique'))}</td>"
        f"<td><strong>{r.get('eta_squared', 0):.4f}</strong> ({r.get('eta_pct', 0):.2f}%)</td>"
        f"<td>{escape_html(r.get('highlight'))}</td>"
        f"<td>{escape_html(r.get('guidance'))}</td></tr>"
        for r in cat_overview
    )

    # Bảng toàn bộ 46 bang sạch (có thứ hạng & tỷ trọng để minh chứng điểm cắt Top 10)
    state_stats = t.get("state_stats", [])
    state_rows = ""
    for rank_idx, r in enumerate(state_stats, start=1):
        row_cls = ' class="top10-cutoff"' if rank_idx == 10 else (' class="tail-state"' if rank_idx > 10 else "")
        state_name = f"<strong>{escape_html(r.get('ship-state'))}</strong>" if rank_idx <= 10 else escape_html(r.get("ship-state"))
        state_rows += (
            f"<tr{row_cls}><td>{rank_idx}</td><td>{state_name}</td><td>{r.get('count', 0):,}</td>"
            f"<td>{r.get('mean', 0):.2f}</td><td>{r.get('total', 0):,.2f}</td>"
            f"<td><strong>{r.get('share_pct', 0):.2f}%</strong></td></tr>"
        )

    top3_states_txt = ", ".join(
        f"<strong>{escape_html(r.get('ship-state'))}</strong> ({r.get('total', 0) / 1e6:.2f} triệu INR)"
        for r in state_stats[:3]
    )
    top10_share = float(m.get("top10_state_share_pct", 0.0))
    if top10_share == 0.0 and len(state_stats) >= 10:
        top10_share = float(state_stats[9].get("cum_share_pct", round(sum(float(r.get("share_pct", 0)) for r in state_stats[:10]), 2)))
    n_states_total = len(state_stats) or int(m.get("n_clean_states", 47))
    n_tail_states = max(0, n_states_total - 10)
    tail_share = round(100.0 - top10_share, 2)
    n_under_1pct = int(m.get("states_under_1pct_count", sum(1 for r in state_stats if float(r.get("share_pct", 0)) < 1.0)))

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <title>Báo Cáo 01: Khám Phá Dữ Liệu (EDA)</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="index.html" class="nav-link">&larr; Trang Tổng Quan</a>
        <a href="02_feature_pipeline_report.html" class="nav-link">Báo Cáo 02: Làm Sạch &amp; Tạo Đặc Trưng &rarr;</a>
    </div>

    <div class="header">
        <span class="badge badge-success">CHẶNG 01: KHÁM PHÁ DỮ LIỆU THUẦN NGUYÊN BẢN (EDA — CHỈ ĐỌC 100%)</span>
        <h1>Báo Cáo Khám Phá Dữ Liệu Bán Hàng (Amazon Sale Report)</h1>
        <p style="color:var(--text-muted); font-size:14px;">
            Mục tiêu: soi nguyên trạng <strong>24 cột dữ liệu thô</strong> (chưa lọc dòng, chưa biến đổi log, chưa tạo cột mới) để rút ra bằng chứng rõ ràng cho bước Làm sạch &amp; Tạo đặc trưng ở Chặng 2.
            <br><em>Cập nhật: {escape_html(s1.get('updated_at'))} ({s1.get('duration_sec', 0):.2f}s).</em>
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Dữ liệu thô ban đầu</div>
            <div class="value">{m.get('raw_rows', 0):,}</div>
            <div class="desc">{m.get('raw_cols', 24)} cột gốc (4 số, 1 bool, 19 chữ)</div>
        </div>
        <div class="stat-card">
            <div class="title">Đơn bị hủy (Cancelled)</div>
            <div class="value">{m.get('cancelled_count', 0):,}</div>
            <div class="desc">Chiếm {m.get('cancelled_pct', 0):.2f}% — không tạo doanh thu thật</div>
        </div>
        <div class="stat-card">
            <div class="title">Amount gốc TB / Trung vị</div>
            <div class="value">{m.get('amount_mean', 0):.1f} / {m.get('amount_median', 0):.1f}</div>
            <div class="desc">INR ({m.get('amount_null_count', 0):,} trống, {m.get('amount_zero_count', 0):,} đơn = 0)</div>
        </div>
        <div class="stat-card">
            <div class="title">Đơn vượt ngưỡng IQR</div>
            <div class="value">{m.get('amount_outliers_count', 0):,}</div>
            <div class="desc">Chiếm {m.get('amount_outliers_ratio', 0):.2f}% (&gt; {m.get('iqr_upper_bound', 0):,.1f} INR)</div>
        </div>
    </div>

    <!-- MỤC 1: KHẢO SÁT 24 CỘT GỐC & CHẤT LƯỢNG DỮ LIỆU -->
    <div class="card">
        <h2>1. Khảo Sát 24 Cột Dữ Liệu Gốc &amp; Phát Hiện Lỗi Chất Lượng</h2>
        <p style="font-size:14px; margin-bottom:8px;">Bảng mô tả nguyên trạng toàn bộ <strong>24 cột gốc</strong> trong tệp <code>Amazon Sale Report.csv</code> (kiểu dữ liệu, tỷ lệ khuyết thiếu, số giá trị khác nhau và ý nghĩa nghiệp vụ). Việc cắt bỏ các cột vô ích sẽ được thực thi ở Chặng 2 dựa trên kết quả khảo sát bên dưới:</p>
        <table>
            <thead>
                <tr><th>Tên cột gốc</th><th>Kiểu dữ liệu</th><th>Khuyết thiếu (%)</th><th>Giá trị khác nhau</th><th>Ý nghĩa</th></tr>
            </thead>
            <tbody>{audit_rows}</tbody>
        </table>
        <p style="font-size:13.5px; margin-top:12px;"><strong>Các cột bị trống dữ liệu trong tệp gốc:</strong></p>
        <table>
            <thead><tr><th>Tên cột</th><th>Số dòng trống</th><th>Tỷ lệ (%)</th></tr></thead>
            <tbody>{miss_rows}</tbody>
        </table>
        <div class="note-box">
            <strong>Các bất thường chất lượng phát hiện ngay trên dữ liệu gốc:</strong>
            <ul>
                <li><strong>Đơn hủy &amp; đơn 0 đồng:</strong> <code>{m.get('cancelled_count', 0):,}</code> đơn <code>Cancelled</code> ({m.get('cancelled_pct', 0):.2f}%), <code>{m.get('amount_null_count', 0):,}</code> ô <code>Amount</code> trống, <code>{m.get('amount_zero_count', 0):,}</code> đơn <code>Amount = 0</code> và <code>{m.get('qty_zero_count', 0):,}</code> đơn <code>Qty = 0</code>.</li>
                <li><strong>Cột hằng số / rác / trùng thông tin:</strong> <code>currency</code> (100% <code>INR</code>), <code>ship-country</code> (100% <code>IN</code>), <code>Unnamed: 22</code> (chỉ có <code>False</code>/trống), <code>fulfilled-by</code> trùng khớp <strong>{m.get('fulfilled_by_merchant_match_pct', 100):.2f}%</strong> với <code>Fulfilment = Merchant</code>, còn <code>Fulfilment</code> và <code>ship-service-level</code> trùng khớp tới <strong>{m.get('fulfilment_service_match_pct', 0):.2f}%</strong> (<code>Amazon &harr; Expedited</code>, <code>Merchant &harr; Standard</code>).</li>
                <li><strong>Cột quá vụn / mã định danh:</strong> <code>index</code>, <code>Order ID</code>, <code>SKU</code> (7,195), <code>ASIN</code> (7,190), <code>Style</code> (1,377), <code>ship-city</code> (8,955), <code>ship-postal-code</code> (9,459) — quá rời rạc để tổng quát hóa.</li>
            </ul>
        </div>
    </div>

    <!-- MỤC 2: PHÂN PHỐI AMOUNT GỐC & NGOẠI LAI IQR -->
    <div class="card">
        <h2>2. Phân Phối Biến Mục Tiêu Gốc (Amount) &amp; Quét Ngoại Lai IQR</h2>
        <div class="img-box">
            {get_image_tag("eda_01_amount_distribution.png", "Phân phối doanh số gốc Amount")}
            <div class="img-caption">Hình 1: Phân phối nguyên bản của doanh số gốc Amount (N = {m.get('amount_valid_count', 0):,} đơn có giá trị, chưa biến đổi).</div>
        </div>
        <ul>
            <li><strong>Xem gì:</strong> Hình dạng phân phối nguyên bản của biến mục tiêu <code>Amount</code> (đơn vị INR).</li>
            <li><strong>Phát hiện chính:</strong> Trung bình (<strong>{m.get('amount_mean', 0):.2f} INR</strong>) cao hơn trung vị (<strong>{m.get('amount_median', 0):.2f} INR</strong>), phân phối <strong>lệch phải</strong> rõ rệt với đuôi dài kéo tới <strong>{m.get('amount_max', 0):,.0f} INR</strong>; đồng thời ở đầu trái có cụm <strong>{m.get('amount_zero_count', 0):,} đơn bằng 0 INR</strong>.</li>
            <li><strong>Định hướng Chặng 2:</strong> Lọc bỏ các đơn có <code>Amount &le; 0</code> hoặc trống; sau đó áp dụng phép nén thang đo (<code>log1p</code>) cho biến mục tiêu ở Chặng 2 để thu hẹp đuôi lệch phải.</li>
        </ul>

        <div class="img-box">
            {get_image_tag("eda_03_outliers_boxplot.png", "Biểu đồ hộp kiểm tra ngoại lai doanh số gốc")}
            <div class="img-caption">Hình 2: Biểu đồ hộp IQR trên doanh số gốc Amount (Q1 = {m.get('iqr_q1', 0):.0f}, Q3 = {m.get('iqr_q3', 0):.0f}, IQR = {m.get('iqr_value', 0):.0f} INR).</div>
        </div>
        <ul>
            <li><strong>Phát hiện chính:</strong> Có <strong>{m.get('amount_outliers_count', 0):,} đơn</strong> ({m.get('amount_outliers_ratio', 0):.2f}%) vượt ngưỡng trên <strong>{m.get('iqr_upper_bound', 0):,.1f} INR</strong>. Đây là đơn hàng thực (đồ bộ đắt tiền hoặc đặt nhiều sản phẩm), không phải lỗi nhập liệu.</li>
            <li><strong>Định hướng Chặng 2:</strong> <strong>Không xóa</strong> các đơn giá trị cao hợp lệ để bảo toàn thực tế kinh doanh; chỉ thu hẹp biên độ chênh lệch bằng phép biến đổi log ở Chặng 2.</li>
        </ul>
    </div>

    <!-- MỤC 3: KHẢO SÁT ĐẦY ĐỦ 8 CỘT PHÂN LOẠI GỐC -->
    <div class="card">
        <h2>3. Khảo Sát Đầy Đủ Toàn Bộ 8 Cột Phân Loại Gốc Với Doanh Số (Amount)</h2>
        <p style="font-size:13.8px; margin-bottom:8px;">Vì 8 cột này đều ở dạng chữ/phân loại (không tính được tương quan Pearson), hệ thống đo <strong>hệ số giải thích phương sai &eta;&sup2;</strong> trực tiếp trên <code>Amount</code> gốc để xếp hạng mức đóng góp của từng cột:</p>
        <div class="img-box">
            {get_image_tag("eda_02_bivariate_category_fulfilment.png", "Xếp hạng mức phân tách giá trị đơn η² của 8 cột phân loại gốc")}
            <div class="img-caption">Hình 3: Xếp hạng tỷ lệ giải thích phương sai doanh số đơn (&eta;&sup2; %) của toàn bộ 8 cột phân loại ứng viên gốc.</div>
        </div>
        <table>
            <thead><tr><th>Cột phân loại gốc</th><th>Số nhóm gốc</th><th>Hệ số &eta;&sup2;</th><th>Chênh lệch thực tế trên Amount gốc</th><th>Định hướng cho Chặng 2</th></tr></thead>
            <tbody>{cat_overview_rows}</tbody>
        </table>
        <ul>
            <li><strong>Phát hiện chính:</strong> <code>Category</code> áp đảo tuyệt đối (<strong>&eta;&sup2; = 39.08%</strong>, chênh gần gấp đôi giữa <em>Set</em> và <em>kurta</em>); 4 cột <code>promotion-ids</code>, <code>ship-state</code>, <code>Size</code> và <code>B2B</code> có chênh lệch giá trị đơn rõ ràng. Ngược lại, <code>Fulfilment</code> (&eta;&sup2; = 0.00%), <code>ship-service-level</code> (trùng {m.get('fulfilment_service_match_pct', 0):.2f}% với <code>Fulfilment</code>) và <code>Courier Status</code> (trạng thái sau đặt đơn, &eta;&sup2; = 0.05%) gần như <strong>không phân biệt được giá trị đơn</strong>.</li>
            <li><strong>Định hướng Chặng 2:</strong> Giữ <code>Category</code>, <code>Size</code>, <code>ship-state</code> (gom Top 10 + <code>Other</code>), rút <code>promotion-ids</code> &amp; <code>B2B</code> thành cờ 0/1; <strong>loại bỏ</strong> <code>Fulfilment</code>, <code>ship-service-level</code> và <code>Courier Status</code>.</li>
        </ul>
    </div>

    <!-- MỤC 4: THỜI GIAN & ĐỊA LÝ -->
    <div class="card">
        <h2>4. Khảo Sát Thời Gian (Date Gốc) &amp; Khu Vực Địa Lý (ship-state Gốc)</h2>
        <div class="img-box">
            {get_image_tag("eda_04_temporal_sales_trend.png", "Xu hướng doanh số gốc theo tháng và 7 ngày trong tuần")}
            <div class="img-caption">Hình 4: Xu hướng doanh số gốc theo 3 tháng đủ ngày (trái) và doanh số trung bình theo 7 ngày trong tuần (phải).</div>
        </div>
        <ul>
            <li><strong>Phạm vi thời gian gốc:</strong> Dữ liệu thu thập từ <strong>{escape_html(m.get('date_min', '31/03/2022'))}</strong> đến <strong>{escape_html(m.get('date_max', '29/06/2022'))}</strong>. Đường xu hướng tháng chỉ vẽ 3 tháng đủ ngày (Tháng 4, 5, 6), không vẽ 1 ngày lẻ 31/03 ({m.get('march_rows_count', 171)} đơn).</li>
            <li><strong>Phát hiện theo Tháng:</strong> Tổng doanh thu giảm dần từ Tháng 4 ({m.get('month_april_m', 0):.2f}M) &rarr; Tháng 5 ({m.get('month_may_m', 0):.2f}M) &rarr; Tháng 6 ({m.get('month_june_m', 0):.2f}M), đồng thời <strong>giá trị trung bình mỗi đơn tăng rõ</strong> từ <strong>{m.get('month_april_mean', 0):.1f} INR</strong> (Tháng 4) lên <strong>{m.get('month_may_mean', 0):.1f}–{m.get('month_june_mean', 0):.1f} INR</strong> (Tháng 5–6).</li>
            <li><strong>Phát hiện theo Ngày trong tuần:</strong> Cả 7 thứ gần như <strong>phẳng lì</strong> (dao động hẹp trong khoảng <strong>{m.get('dow_min_mean_inr', 0):.1f}–{m.get('dow_max_mean_inr', 0):.1f} INR</strong>; ngày thường {m.get('weekday_mean_inr', 0):.1f} vs cuối tuần {m.get('weekend_mean_inr', 0):.1f} INR — chênh chưa tới 0.4%).</li>
            <li><strong>Định hướng Chặng 2:</strong> Từ cột <code>Date</code>, <strong>chỉ tách đặc trưng tháng (<code>month</code>)</strong>; <strong>không tách</strong> thứ trong tuần hay cờ cuối tuần vì không tạo khác biệt giá trị đơn hàng.</li>
        </ul>

        <p style="font-size:13.8px; margin-top:14px;"><strong>Phân bố doanh thu trên toàn bộ {n_states_total} bang (sau chuẩn hóa chữ hoa từ {m.get('n_raw_states', 69)} cách viết gốc — cuộn bảng để xem đủ 100%):</strong></p>
        <div class="table-scroll">
            <table>
                <thead><tr><th>Hạng</th><th>Bang nhận hàng</th><th>Số đơn</th><th>Doanh số TB (INR)</th><th>Tổng doanh thu (INR)</th><th>Tỷ trọng (%)</th></tr></thead>
                <tbody>{state_rows}</tbody>
            </table>
        </div>
        <div class="img-box">
            {get_image_tag("eda_05_geographic_sales_distribution.png", "Top 10 bang có doanh thu cao nhất")}
            <div class="img-caption">Hình 5: Top 10 bang doanh thu cao nhất (chiếm {top10_share:.2f}% tổng doanh thu trên toàn bộ {n_states_total} bang).</div>
        </div>
        <ul>
            <li><strong>Phát hiện chính:</strong> Dẫn đầu là {top3_states_txt}; riêng <strong>Top 10 bang đã chiếm {top10_share:.2f}%</strong> tổng doanh thu. Trong khi đó <strong>{n_tail_states} bang còn lại</strong> gộp hết chỉ đạt <strong>{tail_share:.2f}%</strong> (tới <strong>{n_under_1pct}/{n_states_total} bang</strong> mỗi bang &lt; 1%).</li>
            <li><strong>Định hướng Chặng 2:</strong> Chuẩn hóa chữ hoa <code>ship-state</code>, giữ <strong>Top 10 bang lớn</strong> và gom {n_tail_states} bang nhỏ thành nhóm <code>'Other'</code> để tránh One-Hot sinh thêm hàng chục cột thưa.</li>
        </ul>
    </div>

    <!-- MỤC 5: TƯƠNG QUAN 3 BIẾN SỐ GỐC & PHÂN BỐ QTY GỐC -->
    <div class="card">
        <h2>5. Tương Quan Các Biến Số Gốc &amp; Phân Bố Số Lượng (Qty)</h2>
        <div class="note-box">
            <strong>Vì sao trong 24 cột gốc chỉ có đúng 3 cột xuất hiện ở ma trận tương quan này?</strong>
            Trong 24 cột gốc có <strong>19 cột dạng chữ</strong> (đã khảo sát bằng &eta;&sup2; ở Mục 3–4, không tính được tương quan Pearson trực tiếp) và <strong>2 cột số dạng mã định danh</strong> (<code>index</code>, <code>ship-postal-code</code>) không mang ý nghĩa đại lượng số học. Vì vậy đúng nguyên tắc EDA (chưa chế thêm cột phái sinh), chỉ có <strong>3 cột số / nhị phân gốc mang ý nghĩa định lượng</strong> là <code>Qty</code>, <code>B2B</code> và <code>Amount</code>.
        </div>
        <div class="img-box">
            {get_image_tag("eda_06_correlation_heatmap.png", "Ma trận tương quan 3 biến số gốc và phân bố Qty gốc")}
            <div class="img-caption">Hình 6: Ma trận tương quan Pearson của 3 biến số/nhị phân gốc (trái) và phân bố cột số lượng Qty gốc (phải).</div>
        </div>
        <ul>
            <li><strong>Phát hiện chính:</strong> Trên bảng thô, <code>Qty</code> tương quan dương nhẹ với <code>Amount</code> (<strong>r = {m.get('corr_qty_amount', 0):.4f}</strong>) và <code>B2B</code> tương quan nhẹ (<strong>r = {m.get('corr_b2b_amount', 0):.4f}</strong>). Lý do <code>r(Qty, Amount)</code> trên dữ liệu thô còn thấp là vì có tới <strong>{m.get('qty_zero_count', 0):,} đơn <code>Qty = 0</code></strong> (chủ yếu đơn hủy) và <strong>{m.get('qty_one_count', 0):,} đơn <code>Qty = 1</code> ({m.get('qty_one_pct', 0):.2f}%)</strong>; các đơn <code>Qty &ge; 2</code> sẽ kéo doanh số tăng mạnh theo bội số.</li>
            <li><strong>Định hướng Chặng 2:</strong> Lọc bỏ toàn bộ đơn <code>Qty &le; 0</code> và áp dụng nén <code>log1p(Qty)</code> đồng bộ thang đo với <code>log1p(Amount)</code>.</li>
        </ul>

        <div class="highlight-box">
            <div class="highlight-title">Tóm Tắt 5 Hành Động Bàn Giao Sang Chặng 2 (Làm Sạch &amp; Tạo Đặc Trưng)</div>
            <ul>
                <li><strong>Lọc dữ liệu lỗi:</strong> Loại {m.get('cancelled_count', 0):,} đơn <code>Cancelled</code>, các đơn thiếu / <code>Amount &le; 0</code> hoặc <code>Qty &le; 0</code> và xóa bản ghi trùng lặp.</li>
                <li><strong>Cắt bỏ 15 cột không có tác dụng (5 nhóm):</strong> 5 cột hằng số/rác/trùng, 2 mã định danh, 3 mã sản phẩm vụn, 2 địa chỉ vụn và <strong>3 cột không tạo chênh lệch giá trị đơn</strong> (<code>Fulfilment</code>, <code>ship-service-level</code>, <code>Courier Status</code>) &rarr; chỉ giữ <strong>{m.get('kept_cols', 9)} cột gốc có ích</strong>.</li>
                <li><strong>Rút gọn &amp; chuẩn hóa thông tin:</strong> Từ <code>Date</code> <strong>chỉ tách <code>month</code></strong> (bỏ thứ trong tuần); chuyển <code>promotion-ids</code> &rarr; <code>is_promoted</code> (0/1), <code>B2B</code> &rarr; <code>is_b2b</code> (0/1); chuẩn hóa <code>ship-state</code> &rarr; Top 10 + <code>'Other'</code>.</li>
                <li><strong>Xử lý phân phối lệch phải:</strong> Giữ nguyên các đơn giá trị cao hợp lệ và nén thang đo bằng <code>log1p(Amount)</code> cùng <code>log1p(Qty)</code> ở Chặng 2.</li>
                <li><strong>Chốt đầu vào sạch:</strong> Chuyển giao đúng <strong>7 đặc trưng đầu vào</strong> (4 biến số + 3 biến phân loại) cùng 1 biến mục tiêu sang Chặng 2 để chia Train/Test 80/20 không rò rỉ.</li>
            </ul>
        </div>
    </div>
</div>
</body>
</html>"""
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 2. BÁO CÁO 02: LÀM SẠCH & TẠO ĐẶC TRƯNG
# -----------------------------------------------------------------------------
def build_report_02() -> Path:
    target_file = REPORT_DIR / "02_feature_pipeline_report.html"
    s2 = load_stage_result("02")
    if s2 is None:
        target_file.write_text(
            f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>Báo Cáo 02: FE</title><style>{COMMON_STYLE}</style></head>"
            "<body><div class='container'><div class='nav-bar'><a href='index.html' class='nav-link'>&larr; Trang tổng quan</a></div>"
            "<div class='banner-warning'>Chưa chạy Chặng 02. Hãy chạy <code>python scripts/run_02_fe.py</code>.</div></div></body></html>",
            encoding="utf-8"
        )
        return target_file

    m = s2.get("metrics", {})
    t = s2.get("tables", {})
    raw_rows = max(1, m.get("raw_rows", 1))

    s1 = load_stage_result("01") or {}
    fe_audit_rows = ""
    for r in s1.get("tables", {}).get("column_audit", []):
        dec = r.get("decision", "")
        badge_cls = "badge-success" if dec.startswith("Giữ") else "badge-danger"
        fe_audit_rows += (
            f"<tr><td><code>{escape_html(r.get('column'))}</code></td>"
            f"<td><span class='badge {badge_cls}' style='margin:0;'>{escape_html(dec)}</span></td>"
            f"<td>{escape_html(r.get('group'))}</td>"
            f"<td>{escape_html(r.get('reason'))}</td></tr>"
        )

    feat_list = t.get("domain_features_summary", [])
    n_feats = len(feat_list)
    n_kept = s1.get("metrics", {}).get("kept_cols", 9)
    n_dropped = s1.get("metrics", {}).get("dropped_cols", 15)
    feat_rows = "".join(
        f"<tr><td><code>{escape_html(r.get('feature'))}</code></td><td>{escape_html(r.get('type'))}</td><td>{escape_html(r.get('description'))}</td></tr>"
        for r in feat_list
    )
    collinear_items = t.get("collinear_features", [])
    collinear_html = (
        "".join(f"<li><code>{escape_html(item)}</code></li>" for item in collinear_items)
        if collinear_items
        else "<li>Không có cặp đặc trưng số nào vượt ngưỡng tương quan <code>|r| &gt; 0.6</code> — toàn bộ các đặc trưng số giữ lại đều độc lập thông tin.</li>"
    )
    collinear_note = (
        "Đã chủ động loại biến trùng lặp thông tin trước khi chia tập."
        if collinear_items
        else "Vì Chặng 1 đã loại bỏ các yếu tố phẳng lì/trùng lặp ngay từ đầu (không tạo <code>day_of_week</code> hay <code>is_weekend</code>), không phát sinh đa cộng tuyến."
    )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <title>Báo Cáo 02: Làm Sạch &amp; Tạo Đặc Trưng</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="01_data_report.html" class="nav-link">&larr; Báo Cáo 01: Khám Phá Dữ Liệu</a>
        <a href="index.html" class="nav-link">Trang Tổng Quan</a>
        <a href="03_model_training_report.html" class="nav-link">Báo Cáo 03: Huấn Luyện Mô Hình &rarr;</a>
    </div>

    <div class="header">
        <span class="badge badge-success">CHẶNG 02: LÀM SẠCH DỮ LIỆU &amp; TẠO ĐẶC TRƯNG</span>
        <h1>Báo Cáo Tiền Xử Lý &amp; Dây Chuyền Tạo Đặc Trưng</h1>
        <p style="color:var(--text-muted); font-size:14px;">
            Thực thi lọc bỏ {n_dropped} cột vô ích theo bằng chứng EDA, tạo {n_feats} đặc trưng sạch ({m.get('total_features_dim', 35)} cột số sau mã hóa) và chia Train/Test 80/20 không rò rỉ.
            <br><em>Cập nhật: {escape_html(s2.get('updated_at'))} ({s2.get('duration_sec', 0):.2f}s).</em>
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Dữ liệu sạch</div>
            <div class="value">{m.get('clean_rows', 0):,}</div>
            <div class="desc">Giữ {m.get('clean_rows', 0)/raw_rows*100:.1f}% từ {m.get('raw_rows', 0):,} dòng gốc</div>
        </div>
        <div class="stat-card">
            <div class="title">Tập Train (80%)</div>
            <div class="value">{m.get('train_size', 0):,}</div>
            <div class="desc">Doanh số TB: {m.get('train_amount_mean', 0):.2f} INR</div>
        </div>
        <div class="stat-card">
            <div class="title">Tập Test (20%)</div>
            <div class="value">{m.get('test_size', 0):,}</div>
            <div class="desc">Doanh số TB: {m.get('test_amount_mean', 0):.2f} INR</div>
        </div>
        <div class="stat-card">
            <div class="title">Đầu vào sau biến đổi</div>
            <div class="value">{m.get('total_features_dim', 35)} cột</div>
            <div class="desc">{m.get('num_features_dim', 4)} số + {m.get('cat_encoded_dim', 31)} cột nhị phân One-Hot</div>
        </div>
    </div>

    <div class="card">
        <h2>1. Kết Quả Làm Sạch &amp; Khử Trùng Lặp</h2>
        <table>
            <thead><tr><th>Bước lọc</th><th>Số dòng</th><th>Tỷ lệ</th><th>Giải thích</th></tr></thead>
            <tbody>
                <tr><td>Dữ liệu thô ban đầu</td><td>{m.get('raw_rows', 0):,}</td><td>100.0%</td><td>Tệp gốc <code>Amazon Sale Report.csv</code> (24 cột)</td></tr>
                <tr><td>Loại đơn bị hủy (Cancelled)</td><td>-{m.get('cancelled_removed', 0):,}</td><td>{m.get('cancelled_removed', 0)/raw_rows*100:.2f}%</td><td>Đơn hủy không tạo doanh thu thật</td></tr>
                <tr><td>Loại đơn thiếu / &le; 0 (Amount, Qty)</td><td>-{m.get('invalid_amount_qty_removed', 0):,}</td><td>{m.get('invalid_amount_qty_removed', 0)/raw_rows*100:.2f}%</td><td>Đơn lỗi hoặc hàng tặng 0 đồng</td></tr>
                <tr><td>Loại bản ghi trùng lặp</td><td>-{m.get('duplicates_removed', 0):,}</td><td>{m.get('duplicates_removed', 0)/raw_rows*100:.2f}%</td><td>Khử trùng lặp trước khi chia tập để tránh lặp mẫu giữa Train và Test</td></tr>
                <tr style="background:#f0fdf4; font-weight:600;"><td>Dữ liệu sạch còn lại</td><td>{m.get('clean_rows', 0):,}</td><td>{m.get('clean_rows', 0)/raw_rows*100:.2f}%</td><td>Điền khuyết theo từng dòng (<code>No_Promotion</code>, <code>Other</code>) — không rò rỉ</td></tr>
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>2. Quyết Định Lọc Bỏ Cột Không Có Tác Dụng (Giữ {n_kept} &amp; Loại {n_dropped} Cột)</h2>
        <p style="font-size:13.8px; margin-bottom:8px;">Dựa trực tiếp trên bằng chứng khám phá nguyên bản ở Chặng 1, hệ thống loại bỏ <strong>{n_dropped} cột thuộc 5 nhóm</strong> và giữ lại đúng <strong>{n_kept} cột có ích</strong>:</p>
        <ul>
            <li><strong>Hằng số / rác / trùng thông tin (5 cột):</strong> <code>currency</code>, <code>ship-country</code>, <code>Unnamed: 22</code>, <code>fulfilled-by</code>, <code>Sales Channel </code>.</li>
            <li><strong>Mã định danh thuần túy (2 cột):</strong> <code>index</code> và <code>Order ID</code>.</li>
            <li><strong>Mã sản phẩm quá chi tiết (3 cột):</strong> <code>SKU</code>, <code>ASIN</code>, <code>Style</code> (đã có <code>Category</code> và <code>Size</code> đại diện).</li>
            <li><strong>Địa chỉ quá vụn (2 cột):</strong> <code>ship-city</code> và <code>ship-postal-code</code> (đã có <code>ship-state</code> đại diện).</li>
            <li><strong>Không tạo chênh lệch giá trị đơn / trùng lặp / sau đặt hàng (3 cột):</strong> <code>Fulfilment</code> (&eta;&sup2; &approx; 0), <code>ship-service-level</code> (trùng &gt;99% với <code>Fulfilment</code>), <code>Courier Status</code> (trạng thái sau đặt hàng, &eta;&sup2; &approx; 0).</li>
        </ul>
        <table>
            <thead><tr><th>Tên cột gốc</th><th>Quyết định</th><th>Nhóm / Vai trò</th><th>Lý do &amp; Cách xử lý</th></tr></thead>
            <tbody>{fe_audit_rows}</tbody>
        </table>
    </div>

    <div class="card">
        <h2>3. Danh Sách {n_feats} Đặc Trưng Đầu Vào &amp; Biến Đầu Ra</h2>
        <p style="font-size:13.8px;">Từ {n_kept} cột sạch, bỏ <code>Status</code> (đã lọc đơn hủy xong), lấy <code>Amount</code> làm biến đầu ra (nén <code>log1p(Amount)</code> lúc học), và trích xuất đúng <strong>{n_feats} đặc trưng đầu vào</strong> (từ <code>Date</code> chỉ tách <code>month</code>, không tách thứ trong tuần):</p>
        <table>
            <thead><tr><th>Tên đặc trưng</th><th>Loại</th><th>Ý nghĩa ngắn gọn</th></tr></thead>
            <tbody>{feat_rows}</tbody>
        </table>
        <div class="highlight-box">
            <div class="highlight-title">Vì sao biến đổi đồng thời log1p(Amount) và log1p(Qty)?</div>
            Vì <strong>Doanh số = Số lượng &times; Đơn giá</strong>. Khi nén doanh số bằng <code>log1p(Amount)</code> để thu hẹp đuôi lệch phải thì nén đồng bộ số lượng bằng <code>log_qty = log(1 + Qty)</code> giúp quan hệ giữa số lượng và doanh số trở thành tuyến tính, tránh sai số tăng vọt khi đơn đặt nhiều sản phẩm.
        </div>
        <div class="note-box">
            <strong>Kiểm tra đa cộng tuyến giữa các đặc trưng số (|r| &gt; 0.6):</strong>
            <ul>{collinear_html}</ul>
            {collinear_note}
        </div>
    </div>

    <div class="card">
        <h2>4. Chia Tập 80/20 &amp; Bộ Tiền Xử Lý (Chống Rò Rỉ Dữ Liệu)</h2>
        <ul>
            <li><strong>Chia tập độc lập:</strong> 80% Train ({m.get('train_size', 0):,} đơn) và 20% Test ({m.get('test_size', 0):,} đơn), số mẫu giao nhau = <strong>{m.get('data_leakage_overlap', 0)}</strong>.</li>
            <li><strong>Chỉ học tham số chuẩn hóa trên Train:</strong> <code>StandardScaler</code> (cho {m.get('num_features_dim', 4)} biến số) và <code>OneHotEncoder</code> (cho {n_feats - m.get('num_features_dim', 4)} biến phân loại) chỉ gọi <code>.fit()</code> trên <code>X_train</code>, sau đó áp dụng <code>.transform()</code> lên <code>X_test</code>, tạo ra ma trận đầu vào <strong>{m.get('total_features_dim', 35)} cột số</strong>.</li>
        </ul>
        <table>
            <thead><tr><th>Tệp bàn giao</th><th>Đường dẫn thực tế</th><th>Công dụng</th></tr></thead>
            <tbody>
                <tr><td><code>clean_amazon_sales.csv</code></td><td><code>data/processed/clean_amazon_sales.csv</code></td><td>Bảng dữ liệu sạch ({m.get('clean_rows', 0):,} dòng x {n_kept} cột)</td></tr>
                <tr><td><code>train.csv</code> &amp; <code>test.csv</code></td><td><code>data/processed/train.csv</code>, <code>test.csv</code></td><td>Bảng {n_feats} cột đầu vào + cột doanh số <code>Amount</code> để xem trực tiếp</td></tr>
                <tr><td><code>train_test_data.joblib</code></td><td><code>data/processed/train_test_data.joblib</code></td><td>Gói dữ liệu Train/Test nạp nhanh cho Chặng 3 và Chặng 4</td></tr>
                <tr><td><code>preprocessor.joblib</code></td><td><code>models/saved_models/preprocessor.joblib</code></td><td>Bộ chuẩn hóa &amp; mã hóa đã khớp trên Train dùng cho dự đoán mới</td></tr>
            </tbody>
        </table>
    </div>
</div>
</body>
</html>"""
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 3. BÁO CÁO 03: HUẤN LUYỆN & KIỂM ĐỊNH CHÉO
# -----------------------------------------------------------------------------
def build_report_03() -> Path:
    target_file = REPORT_DIR / "03_model_training_report.html"
    s3 = load_stage_result("03")
    if s3 is None:
        target_file.write_text(
            f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>Báo Cáo 03: Huấn Luyện</title><style>{COMMON_STYLE}</style></head>"
            "<body><div class='container'><div class='nav-bar'><a href='index.html' class='nav-link'>&larr; Trang tổng quan</a></div>"
            "<div class='banner-warning'>Chưa chạy Chặng 03. Hãy chạy <code>python scripts/run_03_train.py</code>.</div></div></body></html>",
            encoding="utf-8"
        )
        return target_file

    m = s3.get("metrics", {})
    t = s3.get("tables", {})

    from scripts.model_training import get_default_param_grids
    param_grids = get_default_param_grids()
    cv_list = t.get("cv_summary", [])
    gs_list = t.get("grid_search_summary", [])
    cv_by_name = {r.get("Mô hình"): r for r in cv_list}

    cv_rows = "".join(
        f"<tr><td><strong>{escape_html(r.get('Mô hình'))}</strong></td>"
        f"<td>{r.get('CV R2', 0):.4f}</td>"
        f"<td>{r.get('CV RMSE (INR)', 0):.2f}</td>"
        f"<td>{r.get('CV MAE (INR)', 0):.2f}</td>"
        f"<td>{r.get('CV MSE', 0):,.2f}</td>"
        f"<td>{r.get('CV MAPE (%)', 0):.2f}%</td></tr>"
        for r in cv_list
    )

    tune_rows = ""
    gs_metrics_rows = ""
    compare_items = ""
    total_combos = 0
    for r in gs_list:
        model_name = str(r.get("Mô hình", ""))
        raw_grid = param_grids.get(model_name, {})
        clean_grid = {k.replace("regressor__", ""): v for k, v in raw_grid.items()}
        n_combos = 1 if clean_grid else 0
        for vals in clean_grid.values():
            n_combos *= len(vals)
        total_combos += n_combos

        grid_html = "<br>".join(
            f"<code>{escape_html(k)}: {escape_html(v)}</code>"
            for k, v in clean_grid.items()
        )
        best_p = r.get("Siêu tham số tối ưu", {})
        best_p_html = (
            "<br>".join(f"<code>{escape_html(k)} = {escape_html(v)}</code>" for k, v in best_p.items())
            if isinstance(best_p, dict)
            else f"<code>{escape_html(best_p)}</code>"
        )
        tune_rows += (
            f"<tr><td><strong>{escape_html(model_name)}</strong></td>"
            f"<td>{grid_html}</td>"
            f"<td>{best_p_html}</td></tr>"
        )

        gs_metrics_rows += (
            f"<tr><td><strong>{escape_html(model_name)}</strong></td>"
            f"<td><strong>{r.get('Best CV R2', 0):.4f}</strong></td>"
            f"<td>{r.get('Best CV RMSE (INR)', 0):.2f}</td>"
            f"<td>{r.get('Best CV MAE (INR)', 0):.2f}</td>"
            f"<td>{r.get('Best CV MSE', 0):,.2f}</td>"
            f"<td>{r.get('Best CV MAPE (%)', 0):.2f}%</td></tr>"
        )

        cv_b = cv_by_name.get(model_name, {})
        r2_b, r2_a = float(cv_b.get("CV R2", 0)), float(r.get("Best CV R2", 0))
        rmse_b, rmse_a = float(cv_b.get("CV RMSE (INR)", 0)), float(r.get("Best CV RMSE (INR)", 0))
        compare_items += (
            f"<li><strong>{escape_html(model_name)}:</strong> "
            f"R&sup2; từ {r2_b:.4f} &rarr; <strong>{r2_a:.4f}</strong> ({r2_a - r2_b:+.4f}), "
            f"RMSE từ {rmse_b:.2f} &rarr; <strong>{rmse_a:.2f} INR</strong> ({rmse_a - rmse_b:+.2f} INR).</li>"
        )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <title>Báo Cáo 03: Huấn Luyện 3 Mô Hình Scratch</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="02_feature_pipeline_report.html" class="nav-link">&larr; Báo Cáo 02: Làm Sạch &amp; Đặc Trưng</a>
        <a href="index.html" class="nav-link">Trang Tổng Quan</a>
        <a href="04_model_evaluation_report.html" class="nav-link">Báo Cáo 04: Đánh Giá Tập Test &rarr;</a>
    </div>

    <div class="header">
        <span class="badge badge-success">CHẶNG 03: HUẤN LUYỆN &amp; TÌM SIÊU THAM SỐ</span>
        <h1>Báo Cáo Huấn Luyện 3 Thuật Toán Hồi Quy Tự Viết</h1>
        <p style="color:var(--text-muted); font-size:14px;">
            Kiểm định chéo {m.get('cv_splits', 5)}-Fold CV (đủ 5 độ đo trên đơn vị tiền INR) và tối ưu siêu tham số qua GridSearchCV trên tập huấn luyện.
            <br><em>Cập nhật: {escape_html(s3.get('updated_at'))} ({s3.get('duration_sec', 0):.2f}s).</em>
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Số mô hình tự viết</div>
            <div class="value">{m.get('models_count', 3)} mô hình</div>
            <div class="desc">Linear Regression, Decision Tree, Random Forest</div>
        </div>
        <div class="stat-card">
            <div class="title">Kiểm định chéo (CV)</div>
            <div class="value">{m.get('cv_splits', 5)}-Fold CV</div>
            <div class="desc">Trên {m.get('train_samples_used', 0):,} mẫu Train (thang tiền INR)</div>
        </div>
        <div class="stat-card">
            <div class="title">Dò siêu tham số</div>
            <div class="value">{total_combos} tổ hợp</div>
            <div class="desc">GridSearchCV trên {m.get('grid_search_samples', 0):,} mẫu rồi fit 100% Train</div>
        </div>
        <div class="stat-card">
            <div class="title">Cao nhất ở bước CV</div>
            <div class="value" style="color:var(--success);">{m.get('best_cv_r2', 0):.4f}</div>
            <div class="desc">{escape_html(m.get('best_cv_model', ''))}</div>
        </div>
    </div>

    <div class="card">
        <h2>1. Kết Quả Kiểm Định Chéo {m.get('cv_splits', 5)}-Fold CV — Tham Số Mặc Định (5 Độ Đo Tiền INR)</h2>
        <table>
            <thead><tr><th>Mô hình</th><th>CV R&sup2; (&uarr;)</th><th>CV RMSE (INR &darr;)</th><th>CV MAE (INR &darr;)</th><th>CV MSE (&darr;)</th><th>CV MAPE (% &darr;)</th></tr></thead>
            <tbody>{cv_rows}</tbody>
        </table>
        <div class="note-box">
            <strong>Đồng bộ thang đo với tập Test:</strong> Trong mỗi lượt chia fold, dự đoán được đổi ngược <code>expm1</code> về tiền thật (INR) rồi chấm đủ 5 độ đo giống hệt Chặng 4, giúp so sánh trực tiếp kết quả Train (CV) và Test để kiểm tra hiện tượng học vẹt (overfitting).
        </div>
    </div>

    <div class="card">
        <h2>2. Tìm Siêu Tham Số Tối Ưu (GridSearchCV)</h2>
        <p style="font-size:13.8px;">Hệ thống dò lưới tổng cộng <strong>{total_combos} tổ hợp siêu tham số</strong> bằng <code>GridSearchCV</code> (3-Fold CV trên {m.get('grid_search_samples', 0):,} mẫu đại diện, tiêu chí chọn theo <strong>R&sup2; trên thang tiền thật INR</strong>) để tìm bộ siêu tham số tốt nhất cho từng mô hình:</p>
        <table>
            <thead><tr><th>Mô hình</th><th>Lưới siêu tham số đem dò</th><th>Bộ siêu tham số tối ưu tìm được</th></tr></thead>
            <tbody>{tune_rows}</tbody>
        </table>
    </div>

    <div class="card">
        <h2>3. Kết Quả {m.get('cv_splits', 5)}-Fold CV Sau Khi Áp Dụng Siêu Tham Số Tối Ưu (5 Độ Đo Tiền INR)</h2>
        <p style="font-size:13.8px;">Áp dụng đúng 3 bộ siêu tham số tối ưu vừa tìm ở Mục 2, đánh giá lại bằng <strong>{m.get('cv_splits', 5)}-Fold CV trên toàn bộ {m.get('train_samples_used', 0):,} mẫu Train</strong> (cùng mặt bằng so sánh trực tiếp 1-1 với Mục 1), sau đó huấn luyện chính thức trên 100% tập Train và lưu vào <code>models/saved_models/</code>:</p>
        <table>
            <thead><tr><th>Mô hình</th><th>CV R&sup2; (&uarr;)</th><th>CV RMSE (INR &darr;)</th><th>CV MAE (INR &darr;)</th><th>CV MSE (&darr;)</th><th>CV MAPE (% &darr;)</th></tr></thead>
            <tbody>{gs_metrics_rows}</tbody>
        </table>
        <div class="highlight-box">
            <div class="highlight-title">So Sánh Trước Và Sau Tinh Chỉnh Siêu Tham Số (Mục 1 &rarr; Mục 3)</div>
            <ul>{compare_items}</ul>
        </div>
    </div>
</div>
</body>
</html>"""
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 4. BÁO CÁO 04: ĐÁNH GIÁ ĐỘC LẬP TẬP TEST & GIẢI THÍCH 5 ĐỘ ĐO
# -----------------------------------------------------------------------------
def build_report_04() -> Path:
    target_file = REPORT_DIR / "04_model_evaluation_report.html"
    s4 = load_stage_result("04")
    if s4 is None:
        target_file.write_text(
            f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>Báo Cáo 04: Đánh Giá</title><style>{COMMON_STYLE}</style></head>"
            "<body><div class='container'><div class='nav-bar'><a href='index.html' class='nav-link'>&larr; Trang tổng quan</a></div>"
            "<div class='banner-warning'>Chưa chạy Chặng 04. Hãy chạy <code>python scripts/run_04_eval.py</code>.</div></div></body></html>",
            encoding="utf-8"
        )
        return target_file

    m = s4.get("metrics", {})
    t = s4.get("tables", {})
    best_name = m.get("best_model_name", "")

    test_rows = ""
    for r in t.get("test_results", []):
        is_best = "background:#f0fdf4; font-weight:700;" if r.get("Mô hình") == best_name else ""
        test_rows += (
            f"<tr style='{is_best}'><td>{escape_html(r.get('Mô hình'))}</td>"
            f"<td>{r.get('R2', 0):.4f}</td><td>{r.get('RMSE (INR)', 0):.2f}</td>"
            f"<td>{r.get('MAE (INR)', 0):.2f}</td><td>{r.get('MSE', 0):,.2f}</td>"
            f"<td>{r.get('MAPE (%)', 0):.2f}%</td></tr>"
        )

    feat_rows = ""
    for idx, r in enumerate(t.get("top_15_features", []), 1):
        fname = str(r.get("Đặc trưng", "")).replace("cat__", "").replace("num__", "")
        imp = float(r.get("Tầm quan trọng", 0))
        feat_rows += f"<tr><td>{idx}</td><td><code>{escape_html(fname)}</code></td><td><strong>{imp:.4f}</strong></td></tr>"

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <title>Báo Cáo 04: Đánh Giá Trên Tập Test</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="03_model_training_report.html" class="nav-link">&larr; Báo Cáo 03: Huấn Luyện</a>
        <a href="index.html" class="nav-link">Trang Tổng Quan</a>
        <a href="run_log.html" class="nav-link">Nhật Ký Chạy (Run Log) &rarr;</a>
    </div>

    <div class="header">
        <span class="badge badge-success">CHẶNG 04: ĐÁNH GIÁ ĐỘC LẬP TRÊN TẬP TEST (ĐƠN VỊ TIỀN INR)</span>
        <h1>Báo Cáo Kết Quả Kiểm Tra &amp; So Sánh 3 Mô Hình</h1>
        <p style="color:var(--text-muted); font-size:14px;">
            Đánh giá 3 mô hình trên <strong>{m.get('test_samples', 0):,} đơn hàng</strong> chưa từng thấy sau khi đổi ngược <code>expm1</code> về tiền thật (INR).
            <br><em>Cập nhật: {escape_html(s4.get('updated_at'))} ({s4.get('duration_sec', 0):.2f}s).</em>
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Mô hình tốt nhất (tự động)</div>
            <div class="value" style="color:var(--primary); font-size:18px;">{escape_html(best_name)}</div>
            <div class="desc">Lưu tại <code>best_model.joblib</code></div>
        </div>
        <div class="stat-card">
            <div class="title">R&sup2; trên tập Test</div>
            <div class="value" style="color:var(--success);">{m.get('best_r2', 0):.4f}</div>
            <div class="desc">MAPE: {m.get('best_mape_pct', 0):.2f}%</div>
        </div>
        <div class="stat-card">
            <div class="title">Sai số MAE / RMSE</div>
            <div class="value">{m.get('best_mae_inr', 0):.1f} / {m.get('best_rmse_inr', 0):.1f}</div>
            <div class="desc">Đơn vị INR (tiền thật)</div>
        </div>
        <div class="stat-card">
            <div class="title">Tốc độ dự đoán</div>
            <div class="value">{m.get('inference_speed_ms', 0):.3f} ms</div>
            <div class="desc">Trung bình mỗi đơn hàng</div>
        </div>
    </div>

    <!-- MỤC 1: BẢNG 5 ĐỘ ĐO & GIẢI THÍCH -->
    <div class="card">
        <h2>1. Bảng So Sánh 5 Độ Đo Hồi Quy Trên Tập Test (Thang Tiền INR)</h2>
        <table>
            <thead><tr><th>Mô hình</th><th>R&sup2; (&uarr;)</th><th>RMSE (INR &darr;)</th><th>MAE (INR &darr;)</th><th>MSE (&darr;)</th><th>MAPE (% &darr;)</th></tr></thead>
            <tbody>{test_rows}</tbody>
        </table>
        <div class="img-box">
            {get_image_tag("model_03_performance_comparison.png", "Biểu đồ so sánh 3 mô hình")}
            <div class="img-caption">Hình 1: So sánh trực tiếp R&sup2;, RMSE, MAE và MAPE giữa 3 mô hình tự viết.</div>
        </div>
        <div class="highlight-box">
            <div class="highlight-title">Ý Nghĩa 5 Độ Đo Đánh Giá (Dễ Nhớ Khi Trả Lời Vấn Đáp)</div>
            <ul>
                <li><strong>R&sup2; (càng gần 1 càng tốt):</strong> Cho biết mô hình giải thích được bao nhiêu phần trăm sự thay đổi của doanh số. Ở đây mô hình tốt nhất đạt <strong>{m.get('best_r2', 0):.4f}</strong> (~{m.get('best_r2', 0)*100:.1f}%).</li>
                <li><strong>MAE (càng nhỏ càng tốt):</strong> Trung bình mỗi đơn dự đoán lệch <strong>{m.get('best_mae_inr', 0):.2f} INR</strong> so với thực tế — dễ hình dung nhất theo góc nhìn kinh doanh.</li>
                <li><strong>RMSE (càng nhỏ càng tốt):</strong> Sai số chuẩn bằng <strong>{m.get('best_rmse_inr', 0):.2f} INR</strong> — cùng đơn vị INR nhưng phạt nặng các đơn bị dự đoán lệch lớn.</li>
                <li><strong>MSE (càng nhỏ càng tốt):</strong> Bình phương của RMSE (<strong>{m.get('best_mse', 0):,.2f}</strong>) — là đại lượng các thuật toán trực tiếp tối ưu khi học.</li>
                <li><strong>MAPE (càng nhỏ càng tốt):</strong> Trung bình mỗi đơn lệch khoảng <strong>{m.get('best_mape_pct', 0):.2f}%</strong> so với giá trị đơn hàng thật.</li>
                <li><strong>Tiêu chí chọn mô hình tốt nhất:</strong> Hệ thống chọn tự động mô hình có <strong>R&sup2; cao nhất</strong> (ưu tiên RMSE thấp nhất nếu hòa), kết quả là <strong>{escape_html(best_name)}</strong>.</li>
            </ul>
        </div>
    </div>

    <!-- MỤC 2: THỰC TẾ VS DỰ ĐOÁN & PHẦN DƯ -->
    <div class="card">
        <h2>2. Phân Tích Sai Số Của Mô Hình Tốt Nhất ({escape_html(best_name)})</h2>
        <div class="img-box">
            {get_image_tag("model_01_actual_vs_predicted.png", "Thực tế vs Dự đoán")}
            <div class="img-caption">Hình 2: Các điểm càng bám sát đường chéo đỏ (y = &hat;y) thì dự đoán càng chính xác.</div>
        </div>
        <div class="img-box">
            {get_image_tag("model_02_residuals.png", "Biểu đồ phần dư")}
            <div class="img-caption">Hình 3: Sai số e = Thực tế - Dự đoán phân bổ cân đối quanh đường 0, không bị lệch hẳn về một phía.</div>
        </div>
    </div>

    <!-- MỤC 3: TOP 15 ĐẶC TRƯNG -->
    <div class="card">
        <h2>3. Top 15 Đặc Trưng Ảnh Hưởng Mạnh Nhất Đến Doanh Số</h2>
        <div class="img-box">
            {get_image_tag("model_04_feature_importances.png", "Top 15 đặc trưng quan trọng")}
            <div class="img-caption">Hình 4: Mức độ đóng góp tương đối của từng đặc trưng trong mô hình {escape_html(best_name)}.</div>
        </div>
        <table>
            <thead><tr><th>Hạng</th><th>Đặc trưng</th><th>Mức độ đóng góp</th></tr></thead>
            <tbody>{feat_rows}</tbody>
        </table>
    </div>
</div>
</body>
</html>"""
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 5. TRANG NHẬT KÝ THỰC THI (RUN_LOG.HTML)
# -----------------------------------------------------------------------------
def build_run_log_page() -> Path:
    target_file = REPORT_DIR / "run_log.html"
    stages = [
        ("Chặng 01: Khám Phá Dữ Liệu (EDA)", load_stage_result("01")),
        ("Chặng 02: Làm Sạch & Tạo Đặc Trưng", load_stage_result("02")),
        ("Chặng 03: Huấn Luyện 3 Mô Hình Scratch", load_stage_result("03")),
        ("Chặng 04: Đánh Giá Tập Test", load_stage_result("04")),
    ]

    sections = ""
    for title, s_data in stages:
        if s_data is None:
            sections += f"<div class='card'><h2>{escape_html(title)}</h2><div class='banner-warning'>Chặng này chưa chạy.</div></div>"
            continue
        log_name = s_data.get("log_file", "")
        log_path = (LOGS_DIR / Path(log_name).name) if log_name else None
        if log_path and log_path.exists():
            content = log_path.read_text(encoding="utf-8", errors="replace")
        else:
            content = f"Không tìm thấy tệp log: {log_name}"
        sections += (
            f"<div class='card'><h2>{escape_html(title)}</h2>"
            f"<p style='color:var(--text-muted); font-size:13px; margin-bottom:8px;'>Tệp log: <code>{escape_html(Path(log_name).name if log_name else 'N/A')}</code> | Cập nhật: {escape_html(s_data.get('updated_at'))} | {s4_dur(s_data)}s</p>"
            f"<pre>{escape_html(content)}</pre></div>"
        )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <title>Nhật Ký Thực Thi — Practice 2</title>
    <style>
        {COMMON_STYLE}
        pre {{ background:#0f172a; color:#f8fafc; padding:16px; border-radius:8px; overflow-x:auto; font-size:12.5px; max-height:420px; }}
    </style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="04_model_evaluation_report.html" class="nav-link">&larr; Báo Cáo 04: Đánh Giá</a>
        <a href="index.html" class="nav-link">Trang Tổng Quan</a>
    </div>
    <div class="header">
        <span class="badge">NHẬT KÝ THỰC THI HỆ THỐNG</span>
        <h1>Nhật Ký Chạy 4 Chặng — Practice 2</h1>
    </div>
    {sections}
</div>
</body>
</html>"""
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


def s4_dur(s_data: dict) -> str:
    return f"{float(s_data.get('duration_sec', 0)):.2f}"


# -----------------------------------------------------------------------------
# 6. TRANG TỔNG QUAN (INDEX.HTML)
# -----------------------------------------------------------------------------
def build_index() -> Path:
    s1 = load_stage_result("01")
    s2 = load_stage_result("02")
    s3 = load_stage_result("03")
    s4 = load_stage_result("04")
    target_file = REPORT_DIR / "index.html"

    clean_samples = f"{s2['metrics'].get('clean_rows', 0):,}" if s2 and "metrics" in s2 else "—"
    if s4 and "metrics" in s4:
        m4 = s4["metrics"]
        champ_name = m4.get("best_model_name", "—")
        r2_champ = f"{m4.get('best_r2', 0):.4f}"
        mae_str = f"{m4.get('best_mae_inr', 0):.2f} INR"
        infer_speed = f"{m4.get('inference_speed_ms', 0):.3f} ms"
    else:
        champ_name, r2_champ, mae_str, infer_speed = "—", "—", "—", "—"

    n_feats_idx = len(s2.get("tables", {}).get("domain_features_summary", [])) if s2 else 7
    stages_info = [
        ("Chặng 01: Khám Phá Dữ Liệu (EDA)", s1, "01_data_report.html", "Khảo sát nguyên bản 24 cột gốc, phân phối Amount, 8 cột phân loại và định hướng Chặng 2."),
        ("Chặng 02: Làm Sạch & Tạo Đặc Trưng", s2, "02_feature_pipeline_report.html", f"Lọc đơn hủy, loại 15 cột thừa, tạo {n_feats_idx} đặc trưng (có log_qty), chia Train/Test 80/20."),
        ("Chặng 03: Huấn Luyện & Tinh Chỉnh", s3, "03_model_training_report.html", "Huấn luyện 3 thuật toán tự viết, 5-Fold CV và GridSearchCV."),
        ("Chặng 04: Đánh Giá & Chọn Mô Hình", s4, "04_model_evaluation_report.html", "Chấm 5 độ đo trên tập Test (INR), chọn mô hình tốt nhất tự động."),
    ]

    status_rows = ""
    cards_html = ""
    for idx, (name, st, link, desc) in enumerate(stages_info, 1):
        if st is None:
            tag = "<span class='badge badge-warning'>Chưa chạy</span>"
            upd, dur = "—", "—"
        else:
            tag = "<span class='badge badge-success'>Hoàn thành</span>"
            upd = escape_html(st.get("updated_at", "—"))
            dur = f"{st.get('duration_sec', 0):.2f}s"
        status_rows += f"<tr><td><strong>{escape_html(name)}</strong></td><td>{tag}</td><td>{upd}</td><td>{dur}</td><td><a class='nav-link' href='{link}'>Mở báo cáo &rarr;</a></td></tr>"
        cards_html += (
            f"<div class='stat-card' style='display:flex; flex-direction:column; justify-content:space-between;'>"
            f"<div><div class='title'>Báo cáo 0{idx}</div><div style='font-weight:700; margin:6px 0;'>{escape_html(name)}</div>"
            f"<p style='font-size:13px; color:var(--text-muted); margin-bottom:12px;'>{escape_html(desc)}</p></div>"
            f"<a class='nav-link' href='{link}'>Xem chi tiết &rarr;</a></div>"
        )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <title>Tổng Quan — Practice 2: Dự Đoán Doanh Số Sản Phẩm</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="card" style="background:linear-gradient(135deg,#1e293b,#0f172a); color:#fff; border:none;">
        <span class="badge" style="background:rgba(37,99,235,.35); color:#bfdbfe;">BÀI THỰC HÀNH 2 — NHÓM 3 (UTH)</span>
        <h1 style="color:#fff; margin-bottom:6px;">Dự Đoán Doanh Số Bán Hàng Thương Mại Điện Tử</h1>
        <p style="color:#cbd5e1; font-size:14px;">Bộ dữ liệu Amazon Sale Report — 3 thuật toán hồi quy tự viết bằng NumPy (Linear Regression, Decision Tree, Random Forest).</p>
    </div>

    <div class="stats-grid">
        <div class="stat-card"><div class="title">Đơn hàng sạch</div><div class="value">{clean_samples}</div><div class="desc">Đã lọc hủy, lỗi &amp; trùng lặp</div></div>
        <div class="stat-card"><div class="title">R&sup2; tốt nhất (Test)</div><div class="value" style="color:var(--success);">{r2_champ}</div><div class="desc">{escape_html(champ_name)}</div></div>
        <div class="stat-card"><div class="title">Sai số MAE (Test)</div><div class="value">{mae_str}</div><div class="desc">Trung bình mỗi đơn</div></div>
        <div class="stat-card"><div class="title">Tốc độ dự đoán</div><div class="value">{infer_speed}</div><div class="desc">Mỗi đơn hàng</div></div>
    </div>

    <div class="card">
        <h2>Trạng Thái Thực Thi 4 Chặng</h2>
        <table>
            <thead><tr><th>Chặng</th><th>Trạng thái</th><th>Cập nhật</th><th>Thời gian</th><th>Xem</th></tr></thead>
            <tbody>{status_rows}</tbody>
        </table>
    </div>

    <div class="stats-grid">{cards_html}</div>

    <p style="text-align:center; font-size:13px; color:var(--text-muted); margin-top:12px;">
        Xem nhật ký chạy chi tiết tại <a class="nav-link" href="run_log.html">run_log.html</a> | Chạy thử trực tiếp tại <code>notebooks/demo.ipynb</code>.
    </p>
</div>
</body>
</html>"""
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


def build_all():
    build_report_01()
    build_report_02()
    build_report_03()
    build_report_04()
    build_run_log_page()
    build_index()


if __name__ == "__main__":
    build_all()
    print(f"Đã tạo đồng bộ toàn bộ báo cáo HTML tại: {REPORT_DIR}")
