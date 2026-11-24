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

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.common import (
    load_stage_result,
    REPORT_DIR,
    IMAGES_DIR,
    LOGS_DIR,
)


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

    # Bảng 24 cột (Giữ 12 / Loại 12)
    audit_rows = ""
    for r in t.get("column_audit", []):
        dec = r.get("decision", "")
        badge_cls = "badge-success" if dec.startswith("Giữ") else "badge-danger"
        audit_rows += (
            f"<tr><td><code>{escape_html(r.get('column'))}</code></td>"
            f"<td>{r.get('missing_pct', 0):.2f}%</td>"
            f"<td>{r.get('nunique', 0):,}</td>"
            f"<td><span class='badge {badge_cls}'>{escape_html(dec)}</span></td>"
            f"<td>{escape_html(r.get('group'))}</td>"
            f"<td>{escape_html(r.get('reason'))}</td></tr>"
        )

    # Bảng ngắn các cột bị trống
    miss_rows = ""
    for r in t.get("missing_summary", []):
        miss_rows += f"<tr><td><code>{escape_html(r.get('column'))}</code></td><td>{r.get('missing_count', 0):,}</td><td>{r.get('missing_pct', 0):.2f}%</td></tr>"

    # Bảng Category & Top 10 Bang
    cat_stats = t.get("category_stats", [])
    cat_rows = "".join(
        f"<tr><td><strong>{escape_html(r.get('Category'))}</strong></td><td>{r.get('count', 0):,}</td>"
        f"<td>{r.get('mean', 0):.2f}</td><td>{r.get('total', 0):,.2f}</td><td>{r.get('share_pct', 0):.2f}%</td></tr>"
        for r in cat_stats
    )
    ful_stats = t.get("fulfilment_stats", [])
    state_stats = t.get("state_stats", [])
    state_rows = "".join(
        f"<tr><td><strong>{escape_html(r.get('ship-state'))}</strong></td><td>{r.get('count', 0):,}</td>"
        f"<td>{r.get('mean', 0):.2f}</td><td>{r.get('total', 0):,.2f}</td><td>{r.get('share_pct', 0):.2f}%</td></tr>"
        for r in state_stats
    )

    # Trích số động từ bảng để phần lời văn khớp 100%
    top_cat_1 = cat_stats[0] if len(cat_stats) > 0 else {"Category": "Set", "share_pct": 0}
    top_cat_2 = cat_stats[1] if len(cat_stats) > 1 else {"Category": "kurta", "share_pct": 0}
    top_2_share = round(float(top_cat_1.get("share_pct", 0)) + float(top_cat_2.get("share_pct", 0)), 2)

    amazon_share = next((r.get("share_pct", 0) for r in ful_stats if r.get("Fulfilment") == "Amazon"), 0)
    top3_states_txt = ", ".join(
        f"<strong>{escape_html(r.get('ship-state'))}</strong> ({r.get('total', 0) / 1e6:.2f} triệu INR)"
        for r in state_stats[:3]
    )
    top10_share = round(sum(float(r.get("share_pct", 0)) for r in state_stats[:10]), 2)

    eta = t.get("eta_squared", {})
    eta_txt = ", ".join(f"<strong>{escape_html(k)}</strong> ({v:.4f})" for k, v in list(eta.items())[:4])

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
        <span class="badge badge-success">CHẶNG 01: KHÁM PHÁ DỮ LIỆU (EDA — CHỈ ĐỌC 100%)</span>
        <h1>Báo Cáo Khám Phá Dữ Liệu Bán Hàng (Amazon Sale Report)</h1>
        <p style="color:var(--text-muted); font-size:14px;">
            Mục tiêu: hiểu rõ cấu trúc dữ liệu thô, tìm lỗi và quy luật thực tế để <strong>định hướng chính xác cho bước Làm sạch &amp; Tạo đặc trưng ở Chặng 2</strong>.
            <br><em>Cập nhật: {escape_html(s1.get('updated_at'))} ({s1.get('duration_sec', 0):.2f}s).</em>
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Dữ liệu thô ban đầu</div>
            <div class="value">{m.get('raw_rows', 0):,}</div>
            <div class="desc">{m.get('raw_cols', 24)} cột gốc (giữ {m.get('kept_cols', 12)}, bỏ {m.get('dropped_cols', 12)})</div>
        </div>
        <div class="stat-card">
            <div class="title">Đơn bị hủy (Cancelled)</div>
            <div class="value">{m.get('cancelled_count', 0):,}</div>
            <div class="desc">Cần lọc bỏ vì không tạo doanh thu thật</div>
        </div>
        <div class="stat-card">
            <div class="title">Doanh số TB / Trung vị</div>
            <div class="value">{m.get('amount_mean', 0):.1f} / {m.get('amount_median', 0):.1f}</div>
            <div class="desc">Đơn vị INR (lệch phải: {m.get('amount_skewness', 0):.2f})</div>
        </div>
        <div class="stat-card">
            <div class="title">Đơn giá trị cao (IQR)</div>
            <div class="value">{m.get('amount_outliers_count', 0):,}</div>
            <div class="desc">Chiếm {m.get('amount_outliers_ratio', 0):.2f}% (&gt; {m.get('iqr_upper_bound', 0):,.1f} INR)</div>
        </div>
    </div>

    <!-- MỤC 1: KHẢO SÁT 24 CỘT -->
    <div class="card">
        <h2>1. Khảo Sát 24 Cột Gốc — Vì Sao Chỉ Giữ 12 Cột Và Loại 12 Cột?</h2>
        <p style="font-size:14px; margin-bottom:8px;">Dựa trên tỷ lệ trống, số lượng giá trị khác nhau và ý nghĩa thực tế của từng cột, nhóm loại <strong>12 cột thuộc 4 nhóm</strong>:</p>
        <ul>
            <li><strong>Hằng số / rác / trùng thông tin (5 cột):</strong> <code>currency</code> (100% INR), <code>ship-country</code> (100% IN), <code>Unnamed: 22</code> (rác), <code>fulfilled-by</code> (trùng 1-1 với <code>Fulfilment=Merchant</code>), <code>Sales Channel </code> (sau khi lọc đơn hủy chỉ còn 100% Amazon.in).</li>
            <li><strong>Mã định danh thuần túy (2 cột):</strong> <code>index</code> (số thứ tự) và <code>Order ID</code> (mã đơn riêng lẻ).</li>
            <li><strong>Mã sản phẩm quá chi tiết (3 cột):</strong> <code>SKU</code>, <code>ASIN</code>, <code>Style</code> (hàng nghìn mã lẻ — đã có <code>Category</code> và <code>Size</code> đại diện gọn hơn).</li>
            <li><strong>Địa chỉ quá vụn (2 cột):</strong> <code>ship-city</code> và <code>ship-postal-code</code> (gần 9.000–9.500 giá trị — đã có <code>ship-state</code> đại diện khu vực).</li>
        </ul>
        <table>
            <thead>
                <tr><th>Tên cột</th><th>Trống (%)</th><th>Số giá trị khác nhau</th><th>Quyết định</th><th>Nhóm / Vai trò</th><th>Lý do ngắn gọn</th></tr>
            </thead>
            <tbody>{audit_rows}</tbody>
        </table>
        <p style="font-size:13.5px; margin-top:12px;"><strong>Các cột thực sự bị trống dữ liệu cần lưu ý:</strong></p>
        <table>
            <thead><tr><th>Tên cột</th><th>Số dòng trống</th><th>Tỷ lệ (%)</th></tr></thead>
            <tbody>{miss_rows}</tbody>
        </table>
    </div>

    <!-- MỤC 2: PHÂN PHỐI & NGOẠI LAI -->
    <div class="card">
        <h2>2. Phân Phối Doanh Số (Amount) &amp; Kiểm Tra Giá Trị Ngoại Lai</h2>
        <div class="img-box">
            {get_image_tag("eda_01_amount_distribution.png", "Phân phối doanh số trước và sau biến đổi log1p")}
            <div class="img-caption">Hình 1: Phân phối doanh số gốc bị lệch phải và phân phối cân đối hơn sau khi lấy log1p.</div>
        </div>
        <ul>
            <li><strong>Xem gì:</strong> Hình dạng phân phối của doanh số đơn hàng <code>Amount</code>.</li>
            <li><strong>Phát hiện chính:</strong> Trung bình ({m.get('amount_mean', 0):.2f} INR) cao hơn trung vị ({m.get('amount_median', 0):.2f} INR), độ lệch phải là <strong>{m.get('amount_skewness', 0):.2f}</strong> do có các đơn giá trị cao kéo đuôi sang phải. Khi thử nén bằng <code>log1p(Amount)</code>, phân phối cân đối hơn (độ lệch về <strong>{m.get('amount_log_skewness', 0):.2f}</strong>).</li>
            <li><strong>Định hướng Chặng 2:</strong> Áp dụng biến đổi <code>log1p</code> cho biến mục tiêu <code>Amount</code> (và <code>log1p</code> cho số lượng <code>Qty</code> để đồng bộ thang đo).</li>
        </ul>

        <div class="img-box">
            {get_image_tag("eda_03_outliers_boxplot.png", "Biểu đồ hộp kiểm tra ngoại lai doanh số")}
            <div class="img-caption">Hình 2: Biểu đồ hộp xác định ngưỡng ngoại lai trên theo khoảng tứ phân vị IQR.</div>
        </div>
        <ul>
            <li><strong>Xem gì:</strong> Các đơn hàng có doanh số vượt ngưỡng thông thường theo quy tắc IQR (Q1 = {m.get('iqr_q1', 0):.1f}, Q3 = {m.get('iqr_q3', 0):.1f}, IQR = {m.get('iqr_value', 0):.1f} INR).</li>
            <li><strong>Phát hiện chính:</strong> Có <strong>{m.get('amount_outliers_count', 0):,} đơn</strong> ({m.get('amount_outliers_ratio', 0):.2f}%) vượt ngưỡng <strong>{m.get('iqr_upper_bound', 0):,.1f} INR</strong>. Đây là các đơn mua thật (đồ bộ đắt tiền hoặc mua nhiều sản phẩm cùng lúc), không phải lỗi nhập liệu.</li>
            <li><strong>Định hướng Chặng 2:</strong> <strong>Không xóa</strong> các đơn giá trị cao này để giữ đúng thực tế bán hàng; chỉ dùng phép nén <code>log1p</code> để thu hẹp biên độ chênh lệch.</li>
        </ul>
    </div>

    <!-- MỤC 3: NGÀNH HÀNG & KÊNH -->
    <div class="card">
        <h2>3. Doanh Số Theo Ngành Hàng &amp; Kênh Giao Hàng</h2>
        <div class="note-box">
            <strong>Mức độ liên hệ giữa từng cột phân loại với doanh số (hệ số giải thích phương sai &eta;&sup2;):</strong> {eta_txt}. Ngành hàng <code>Category</code> là yếu tố tạo chênh lệch giá trị đơn hàng mạnh nhất.
        </div>
        <div class="img-box">
            {get_image_tag("eda_02_bivariate_category_fulfilment.png", "Doanh số theo ngành hàng và kênh hoàn tất")}
            <div class="img-caption">Hình 3: Tổng doanh thu theo nhóm ngành hàng và theo kênh xử lý đơn.</div>
        </div>
        <table>
            <thead><tr><th>Ngành hàng</th><th>Số đơn</th><th>Doanh số TB (INR)</th><th>Tổng doanh thu (INR)</th><th>Tỷ trọng (%)</th></tr></thead>
            <tbody>{cat_rows}</tbody>
        </table>
        <ul>
            <li><strong>Phát hiện chính:</strong> Hai nhóm <strong>{escape_html(top_cat_1.get('Category'))}</strong> ({top_cat_1.get('share_pct', 0):.2f}%) và <strong>{escape_html(top_cat_2.get('Category'))}</strong> ({top_cat_2.get('share_pct', 0):.2f}%) chiếm tới <strong>{top_2_share:.2f}%</strong> tổng doanh thu và có mức giá trung bình chênh nhau rất rõ; kênh Amazon xử lý <strong>{amazon_share:.2f}%</strong> doanh thu.</li>
            <li><strong>Định hướng Chặng 2:</strong> Giữ các cột phân loại <code>Category</code>, <code>Size</code>, <code>Fulfilment</code>, <code>ship-service-level</code>, <code>Courier Status</code> và chuyển sang dạng số (mã hóa One-Hot).</li>
        </ul>
    </div>

    <!-- MỤC 4: THỜI GIAN & ĐỊA LÝ -->
    <div class="card">
        <h2>4. Xu Hướng Theo Thời Gian &amp; Khu Vực Địa Lý</h2>
        <div class="img-box">
            {get_image_tag("eda_04_temporal_sales_trend.png", "Xu hướng doanh số theo tháng và ngày trong tuần")}
            <div class="img-caption">Hình 4: Doanh thu theo tháng và giá trị đơn trung bình theo từng ngày trong tuần.</div>
        </div>
        <ul>
            <li><strong>Phạm vi thời gian của bộ dữ liệu:</strong> Dữ liệu gốc chỉ thu thập trong Quý 2/2022 từ <strong>{escape_html(m.get('date_min', '31/03/2022'))}</strong> đến <strong>{escape_html(m.get('date_max', '29/06/2022'))}</strong>. Biểu đồ chỉ vẽ <strong>3 tháng đủ ngày</strong> (Tháng 4, 5, 6), không vẽ 1 ngày lẻ 31/03 ({m.get('march_rows_count', 171)} đơn) để tránh làm tụt đường xu hướng gây hiểu nhầm.</li>
            <li><strong>Phát hiện chính:</strong> Doanh thu cao nhất vào tháng 4 ({m.get('month_april_m', 0):.2f} triệu INR), giảm dần sang tháng 5 ({m.get('month_may_m', 0):.2f} triệu INR) và tháng 6 ({m.get('month_june_m', 0):.2f} triệu INR). Doanh số trung bình cuối tuần ({m.get('weekend_mean_inr', 0):.1f} INR) nhỉnh hơn ngày thường ({m.get('weekday_mean_inr', 0):.1f} INR).</li>
            <li><strong>Định hướng Chặng 2:</strong> Từ cột <code>Date</code>, tách thêm 2 cột số là tháng (<code>month</code>) và thứ trong tuần (<code>day_of_week</code>).</li>
        </ul>

        <div class="img-box">
            {get_image_tag("eda_05_geographic_sales_distribution.png", "Top 10 bang có doanh thu cao nhất")}
            <div class="img-caption">Hình 5: Top 10 bang đóng góp doanh thu cao nhất tại Ấn Độ.</div>
        </div>
        <table>
            <thead><tr><th>Bang nhận hàng</th><th>Số đơn</th><th>Doanh số TB (INR)</th><th>Tổng doanh thu (INR)</th><th>Tỷ trọng (%)</th></tr></thead>
            <tbody>{state_rows}</tbody>
        </table>
        <ul>
            <li><strong>Phát hiện chính:</strong> Cột <code>ship-state</code> gốc có {m.get('n_raw_states', 69)} cách ghi hoa/thường khác nhau (chuẩn hóa chữ hoa còn {m.get('n_clean_states', 48)} bang/vùng). Riêng 3 bang đầu gồm {top3_states_txt}; Top 10 bang đã chiếm <strong>{top10_share:.2f}%</strong> tổng doanh thu.</li>
            <li><strong>Định hướng Chặng 2:</strong> Chuẩn hóa chữ hoa cột <code>ship-state</code>, giữ Top 10 bang lớn và gộp các bang nhỏ còn lại thành nhóm <code>'Other'</code> để tránh sinh quá nhiều cột thừa.</li>
        </ul>
    </div>

    <!-- MỤC 5: TƯƠNG QUAN -->
    <div class="card">
        <h2>5. Kiểm Tra Tương Quan Giữa Các Biến Số</h2>
        <div class="img-box">
            {get_image_tag("eda_06_correlation_heatmap.png", "Ma trận tương quan các biến số và doanh số gốc Amount")}
            <div class="img-caption">Hình 6: Hệ số tương quan Pearson giữa các biến số và doanh số gốc Amount (tính trên các đơn có Amount &gt; 0).</div>
        </div>
        <ul>
            <li><strong>Phát hiện chính:</strong> Số lượng <code>Qty</code> có tương quan thuận với doanh số gốc <code>Amount</code> (r = {m.get('corr_qty_amount', 0):.2f}). Đặc biệt, cặp <code>day_of_week</code> và <code>is_weekend</code> có tương quan rất cao (<strong>r = {m.get('corr_dow_weekend', 0):.2f} &gt; 0.6</strong>) vì hai cột này phản ánh trùng thông tin ngày trong tuần.</li>
            <li><strong>Định hướng Chặng 2:</strong> Loại bỏ cột <code>is_weekend</code> sau khi kiểm tra tương quan, chỉ giữ <code>day_of_week</code> để tránh trùng lặp thông tin.</li>
        </ul>

        <div class="highlight-box">
            <div class="highlight-title">Tóm Tắt 5 Hành Động Bàn Giao Sang Chặng 2 (Làm Sạch &amp; Tạo Đặc Trưng)</div>
            <ul>
                <li>Loại {m.get('cancelled_count', 0):,} đơn hủy và các đơn thiếu / không hợp lệ (<code>Amount &le; 0</code> hoặc <code>Qty &le; 0</code>), giữ đúng 12 cột có ích.</li>
                <li>Xóa dòng trùng lặp và điền dữ liệu trống theo quy tắc từng dòng (<code>No_Promotion</code>, <code>Unshipped</code>, <code>Other</code>).</li>
                <li>Tạo đặc trưng mới từ ngày tháng, khuyến mãi, B2B và gom nhóm Top 10 bang + <code>Other</code>.</li>
                <li>Nén phân phối bằng <code>log1p(Amount)</code> và <code>log1p(Qty)</code> thay vì xóa đơn giá trị cao.</li>
                <li>Loại cột <code>is_weekend</code> do tương quan cao (r = {m.get('corr_dow_weekend', 0):.2f}) với <code>day_of_week</code>.</li>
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

    feat_rows = "".join(
        f"<tr><td><code>{escape_html(r.get('feature'))}</code></td><td>{escape_html(r.get('type'))}</td><td>{escape_html(r.get('description'))}</td></tr>"
        for r in t.get("domain_features_summary", [])
    )
    collinear_items = t.get("collinear_features", [])
    collinear_html = "".join(f"<li><code>{escape_html(item)}</code></li>" for item in collinear_items) or "<li>Không có cặp biến nào vượt ngưỡng 0.6.</li>"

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
            Biến dữ liệu thô thành bảng đầu vào sạch ({m.get('total_features_dim', 42)} cột số) và chia tập Train/Test 80/20 không rò rỉ dữ liệu.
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
            <div class="value">{m.get('total_features_dim', 42)} cột</div>
            <div class="desc">{m.get('num_features_dim', 5)} số + {m.get('cat_encoded_dim', 37)} cột nhị phân One-Hot</div>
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
                <tr style="background:#f0fdf4; font-weight:600;"><td>Dữ liệu sạch còn lại</td><td>{m.get('clean_rows', 0):,}</td><td>{m.get('clean_rows', 0)/raw_rows*100:.2f}%</td><td>Điền khuyết theo từng dòng (<code>No_Promotion</code>, <code>Unshipped</code>, <code>Other</code>) — không rò rỉ</td></tr>
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>2. Danh Sách 11 Đặc Trưng Đầu Vào &amp; Biến Đầu Ra</h2>
        <p style="font-size:13.8px;">Từ 12 cột sạch, bỏ <code>Status</code> (đã lọc xong), lấy <code>Amount</code> làm biến đầu ra (nén <code>log1p(Amount)</code> lúc học), và trích xuất đúng <strong>11 cột đầu vào</strong>:</p>
        <table>
            <thead><tr><th>Tên đặc trưng</th><th>Loại</th><th>Ý nghĩa ngắn gọn</th></tr></thead>
            <tbody>{feat_rows}</tbody>
        </table>
        <div class="highlight-box">
            <div class="highlight-title">Vì sao biến đổi đồng thời log1p(Amount) và log1p(Qty)?</div>
            Vì <strong>Doanh số = Số lượng &times; Đơn giá</strong>. Khi lấy log cho doanh số thì cũng nên lấy log cho số lượng (<code>log_qty = log(1 + Qty)</code>) để quan hệ giữa số lượng và doanh số trở thành đường thẳng, tránh sai số tăng vọt khi đơn đặt nhiều sản phẩm.
        </div>
        <div class="note-box">
            <strong>Kiểm tra trùng lặp thông tin (tương quan |r| &gt; 0.6):</strong>
            <ul>{collinear_html}</ul>
            Đã chủ động bỏ <code>is_weekend</code> và chỉ giữ <code>day_of_week</code>.
        </div>
    </div>

    <div class="card">
        <h2>3. Chia Tập 80/20 &amp; Bộ Tiền Xử Lý (Chống Rò Rỉ Dữ Liệu)</h2>
        <ul>
            <li><strong>Chia tập độc lập:</strong> 80% Train ({m.get('train_size', 0):,} đơn) và 20% Test ({m.get('test_size', 0):,} đơn), số mẫu giao nhau = <strong>{m.get('data_leakage_overlap', 0)}</strong>.</li>
            <li><strong>Chỉ học tham số chuẩn hóa trên Train:</strong> <code>StandardScaler</code> (cho 5 biến số) và <code>OneHotEncoder</code> (cho 6 biến phân loại) chỉ gọi <code>.fit()</code> trên <code>X_train</code>, sau đó áp dụng <code>.transform()</code> lên <code>X_test</code>, tạo ra ma trận đầu vào <strong>{m.get('total_features_dim', 42)} cột số</strong>.</li>
        </ul>
        <table>
            <thead><tr><th>Tệp bàn giao</th><th>Đường dẫn thực tế</th><th>Công dụng</th></tr></thead>
            <tbody>
                <tr><td><code>clean_amazon_sales.csv</code></td><td><code>data/processed/clean_amazon_sales.csv</code></td><td>Bảng dữ liệu sạch ({m.get('clean_rows', 0):,} dòng x 12 cột)</td></tr>
                <tr><td><code>train.csv</code> &amp; <code>test.csv</code></td><td><code>data/processed/train.csv</code>, <code>test.csv</code></td><td>Bảng 11 cột đầu vào + cột doanh số <code>Amount</code> để xem trực tiếp</td></tr>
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

    stages_info = [
        ("Chặng 01: Khám Phá Dữ Liệu (EDA)", s1, "01_data_report.html", "Khảo sát 24 cột, phân phối, ngoại lai và định hướng cho Chặng 2."),
        ("Chặng 02: Làm Sạch & Tạo Đặc Trưng", s2, "02_feature_pipeline_report.html", "Lọc đơn hủy, tạo 11 đặc trưng (có log_qty), chia Train/Test 80/20."),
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
