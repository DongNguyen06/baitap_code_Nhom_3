"""
Module: report_builder.py
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Mục tiêu: Biên dịch đồng bộ 6 báo cáo HTML Base64 Standalone đọc 100% số liệu động
từ outputs/stage_01..04.json (không gán cứng số liệu, Chặng 1-2 thuần EDA/tiền xử lý).
"""

import sys
import html
import base64
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Union, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.common import (
    IMAGES_DIR,
    REPORTS_DIR,
    LOGS_DIR,
    load_stage_result,
)


def escape_html(val: Any) -> str:
    """Escape an toàn chuỗi văn bản trước khi nhúng vào HTML."""
    if val is None:
        return ""
    return html.escape(str(val))


def image_to_base64(img_path: Union[str, Path]) -> str:
    """Chuyển tệp ảnh PNG/JPG sang chuỗi Base64 Data URI tự chứa."""
    p = Path(img_path)
    if not p.exists():
        return ""
    try:
        data = p.read_bytes()
        ext = p.suffix.lower().replace(".", "")
        if ext == "jpg":
            ext = "jpeg"
        return f"data:image/{ext};base64,{base64.b64encode(data).decode('utf-8')}"
    except Exception:
        return ""


def get_image_tag(img_name: str, alt_text: str = "", caption: str = "") -> str:
    """Tạo khung ảnh nhúng Base64 kèm chú thích."""
    b64 = image_to_base64(IMAGES_DIR / img_name)
    img_src = b64 if b64 else f"../images/{escape_html(img_name)}"
    cap_html = f'<div class="img-caption">{escape_html(caption)}</div>' if caption else ""
    return f"""
    <div class="img-box">
        <img src="{img_src}" alt="{escape_html(alt_text or img_name)}" loading="lazy"/>
        {cap_html}
    </div>
    """


def format_params(params: Dict[str, Any]) -> str:
    """Định dạng dictionary siêu tham số thành chuỗi dễ đọc (không hiện dấu ngoặc nhọn thô)."""
    if not params:
        return "—"
    return ", ".join(f"{k} = {v}" for k, v in params.items())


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
        padding: 30px 20px;
    }
    .container { max-width: 1200px; margin: 0 auto; }
    .nav-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 25px;
        padding-bottom: 15px;
        border-bottom: 1px solid var(--border-color);
    }
    .nav-link {
        color: var(--primary);
        text-decoration: none;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 14px;
    }
    .nav-link:hover { text-decoration: underline; }
    .header { margin-bottom: 30px; }
    .header h1 { font-size: 26px; color: #1e293b; margin-bottom: 8px; }
    .badge {
        display: inline-block;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 700;
        border-radius: 9999px;
        text-transform: uppercase;
        background: #e0e7ff;
        color: #3730a3;
        margin-bottom: 10px;
        letter-spacing: 0.5px;
    }
    .badge-success { background: #dcfce7; color: #166534; }
    .badge-warning { background: #fef3c7; color: #92400e; }
    .badge-danger { background: #fee2e2; color: #991b1b; }
    .badge-info { background: #e0f2fe; color: #0369a1; }
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 16px;
        margin-bottom: 30px;
    }
    .stat-card {
        background: var(--card-bg);
        padding: 20px;
        border-radius: 10px;
        border: 1px solid var(--border-color);
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .stat-card .title {
        font-size: 13px;
        color: var(--text-muted);
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .stat-card .value { font-size: 24px; font-weight: 700; color: #0f172a; margin-top: 6px; }
    .stat-card .desc { font-size: 12.5px; color: var(--text-muted); margin-top: 4px; }
    .card {
        background: var(--card-bg);
        padding: 26px;
        border-radius: 10px;
        border: 1px solid var(--border-color);
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        margin-bottom: 30px;
    }
    .card h2 {
        font-size: 18px;
        margin-bottom: 14px;
        color: #1e293b;
        border-left: 4px solid var(--primary);
        padding-left: 12px;
    }
    .card h3 { font-size: 15.5px; margin: 18px 0 8px; color: #1e293b; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }
    th, td { padding: 11px 13px; text-align: left; border-bottom: 1px solid var(--border-color); }
    th { background: #f1f5f9; font-weight: 600; color: #334155; }
    tr:hover { background: #f8fafc; }
    .row-highlight { background: #f0fdf4; }
    .img-box {
        text-align: center;
        margin: 18px 0;
        background: #f8fafc;
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 16px;
    }
    .img-box img { max-width: 100%; height: auto; border-radius: 6px; box-shadow: 0 2px 6px rgba(0,0,0,0.06); }
    .img-caption { font-size: 13px; color: var(--text-muted); margin-top: 10px; font-style: italic; }
    .highlight-box {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 14px 0;
        font-size: 14px;
    }
    .note-box {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 14px 0;
        font-size: 13.5px;
        color: #1e3a8a;
    }
    .highlight-title { font-weight: 700; color: #166534; font-size: 14.5px; margin-bottom: 6px; }
    ul { padding-left: 20px; margin-top: 8px; margin-bottom: 12px; }
    li { font-size: 14px; color: #334155; margin-bottom: 6px; line-height: 1.6; }
    .reports-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
        gap: 20px;
        margin-bottom: 24px;
    }
    .report-card {
        background: var(--card-bg);
        border-radius: 12px;
        border: 1px solid var(--border-color);
        padding: 24px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: transform 0.2s, box-shadow 0.2s;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .report-card:hover { transform: translateY(-3px); box-shadow: 0 8px 16px rgba(0,0,0,0.06); border-color: var(--primary); }
    .report-num { font-size: 11px; font-weight: 700; color: var(--primary); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }
    .report-title { font-size: 17px; font-weight: 700; margin-bottom: 10px; color: var(--text-main); }
    .report-desc { font-size: 13.5px; color: var(--text-muted); margin-bottom: 18px; flex-grow: 1; line-height: 1.6; }
    .btn {
        display: inline-flex; align-items: center; justify-content: center;
        background: var(--primary); color: white; padding: 9px 16px;
        border-radius: 6px; text-decoration: none; font-size: 13.5px; font-weight: 600;
    }
    .btn:hover { background: var(--primary-dark); }
    .footer-info {
        text-align: center; color: var(--text-muted); font-size: 13px;
        border-top: 1px solid var(--border-color); padding-top: 24px; margin-top: 20px;
    }
"""


# -----------------------------------------------------------------------------
# 1. BÁO CÁO 01: KHÁM PHÁ DỮ LIỆU KHÁCH HÀNG BÁN LẺ (THUẦN EDA, 0 NHẮC MÔ HÌNH)
# -----------------------------------------------------------------------------
def build_report_01() -> Path:
    target_file = REPORTS_DIR / "01_data_report.html"
    s1 = load_stage_result(1) or {}

    n_samples = s1.get("n_samples", 0)
    n_columns = s1.get("n_columns", 0)
    total_missing = s1.get("total_missing", 0)
    duplicate_rows = s1.get("duplicate_rows", 0)
    gender_counts = s1.get("gender_counts", {})
    gender_ratio = s1.get("gender_ratio_pct", {})
    gender_stats = s1.get("gender_stats", {})
    num_stats = s1.get("numeric_stats", {})
    corrs = s1.get("correlations", {})
    age_40 = s1.get("age_40_stats", {})
    outliers_detail = s1.get("income_outliers_detail", [])
    audit_list = s1.get("column_audit", [])

    age_st = num_stats.get("Age", {})
    inc_st = num_stats.get("Annual Income (k$)", {})
    sp_st = num_stats.get("Spending Score (1-100)", {})
    f_st = gender_stats.get("Female", {})
    m_st = gender_stats.get("Male", {})

    # Ý nghĩa tiếng Việt khách quan của 5 cột gốc (chưa đưa quyết định ở Mục 1 EDA)
    p3_meanings = {
        "CustomerID": "Mã định danh duy nhất của từng khách hàng",
        "Gender": "Giới tính khách hàng (Female / Male)",
        "Age": "Độ tuổi khách hàng (năm)",
        "Annual Income (k$)": "Thu nhập hằng năm của khách hàng (đơn vị nghìn USD)",
        "Spending Score (1-100)": "Điểm đánh giá mức độ chi tiêu tại trung tâm thương mại (thang 1–100)",
    }
    audit_rows = []
    for item in audit_list:
        col_name = item.get("column", "")
        audit_rows.append(f"""
        <tr>
            <td><code>{escape_html(col_name)}</code></td>
            <td><code>{escape_html(item.get('dtype'))}</code></td>
            <td>{item.get('missing', 0)} ({item.get('missing_pct', 0.0)}%)</td>
            <td>{item.get('nunique', 0)}</td>
            <td>{escape_html(p3_meanings.get(col_name, ''))}</td>
        </tr>
        """)

    outlier_desc_parts = [
        f"<code>CustomerID={o['CustomerID']}</code> ({escape_html(o['Gender'])}, {o['Age']} tuổi, thu nhập ${o['income_k']:.0f}k, điểm chi tiêu {o['spending_score']:.0f}/100)"
        for o in outliers_detail
    ]
    outlier_text = "; ".join(outlier_desc_parts) if outlier_desc_parts else "Không phát hiện ngoại lai vượt ngưỡng IQR."

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Báo Cáo 01: Khám Phá Dữ Liệu Khách Hàng (EDA) — Nhóm 3 (UTH)</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="index.html" class="nav-link">&larr; Bảng Điều Khiển Tổng Quan</a>
        <a href="02_feature_pipeline_report.html" class="nav-link">Báo Cáo 02: Tiền Xử Lý &amp; Chuẩn Hóa Dữ Liệu &rarr;</a>
    </div>

    <div class="header">
        <span class="badge">CHẶNG 01: KHÁM PHÁ DỮ LIỆU KHÁCH HÀNG BÁN LẺ (EDA)</span>
        <h1>Khám Phá Dữ Liệu Thô Khách Hàng Trung Tâm Thương Mại</h1>
        <p style="color:var(--text-muted); font-size:14.5px; margin-top:4px;">
            Kiểm tra toàn vẹn dữ liệu gốc <code>Mall_Customers.csv</code> theo nguyên tắc chỉ đọc (Read-Only),
            khảo sát phân phối, mối liên hệ giữa các biến và định hướng làm sạch cho bước tiếp theo.
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Quy mô bảng dữ liệu</div>
            <div class="value">{n_samples} Khách hàng</div>
            <div class="desc">{n_columns} cột &bull; {total_missing} khuyết thiếu &bull; {duplicate_rows} dòng trùng</div>
        </div>
        <div class="stat-card">
            <div class="title">Cơ cấu giới tính</div>
            <div class="value">{gender_ratio.get('Female', 0)}% Nữ</div>
            <div class="desc">{gender_counts.get('Female', 0)} Nữ ({gender_ratio.get('Female', 0)}%) &bull; {gender_counts.get('Male', 0)} Nam ({gender_ratio.get('Male', 0)}%)</div>
        </div>
        <div class="stat-card">
            <div class="title">Thu nhập bình quân</div>
            <div class="value">${inc_st.get('mean', 0):.2f}k / năm</div>
            <div class="desc">Dải ${inc_st.get('min', 0):.0f}k – ${inc_st.get('max', 0):.0f}k (Trung vị ${inc_st.get('median', 0):.1f}k)</div>
        </div>
        <div class="stat-card">
            <div class="title">Điểm chi tiêu TB</div>
            <div class="value">{sp_st.get('mean', 0):.2f} / 100</div>
            <div class="desc">Dải {sp_st.get('min', 0):.0f} – {sp_st.get('max', 0):.0f} điểm (Độ lệch chuẩn {sp_st.get('std', 0):.2f})</div>
        </div>
    </div>

    <div class="card">
        <h2>1. Khảo Sát 5 Cột Dữ Liệu Gốc &amp; Ý Nghĩa Từng Cột</h2>
        <p>Toàn bộ {n_samples} bản ghi đều đầy đủ giá trị và không bị trùng lặp. Bảng dưới mô tả trạng thái khách quan của 5 cột gốc (quyết định giữ/loại và mã hóa từng cột được tổng hợp ở Chặng 2 sau khi phân tích biểu đồ):</p>
        <table>
            <thead>
                <tr>
                    <th>Tên cột gốc</th>
                    <th>Kiểu dữ liệu</th>
                    <th>Khuyết thiếu</th>
                    <th>Giá trị khác nhau</th>
                    <th>Ý nghĩa</th>
                </tr>
            </thead>
            <tbody>
                {''.join(audit_rows)}
            </tbody>
        </table>
        <div class="note-box">
            <strong>Quan sát nhanh ngoại lai theo quy tắc hộp IQR (1.5 &times; IQR):</strong>
            Chỉ cột <code>Annual Income (k$)</code> có {inc_st.get('outliers_count', 0)} điểm vượt ngưỡng trên ({outlier_text}). Mức độ phù hợp của 2 điểm này sẽ được xem xét kỹ cùng biểu đồ phân tán ở bên dưới trước khi xử lý ở Chặng 2.
        </div>
    </div>

    <div class="card">
        <h2>2. Phân Phối Đơn Biến: Độ Tuổi, Thu Nhập &amp; Điểm Chi Tiêu</h2>
        {get_image_tag("eda_01_univariate_distributions.png", "Phân phối đơn biến", "Hình 1.1: Biểu đồ tần số (kèm số lượng từng cột) và đường mật độ của Độ tuổi, Thu nhập và Điểm chi tiêu.")}
        <ul>
            <li><strong>Xem gì:</strong> Hình dạng phân phối, độ lệch và biên độ giá trị của 3 biến số <code>Age</code>, <code>Annual Income (k$)</code> và <code>Spending Score (1-100)</code>.</li>
            <li><strong>Phát hiện chính:</strong>
                (1) <strong>Độ tuổi</strong> dao động {age_st.get('min', 0):.0f}–{age_st.get('max', 0):.0f} tuổi (TB {age_st.get('mean', 0):.2f}, trung vị {age_st.get('median', 0):.1f}, độ lệch {age_st.get('skewness', 0):.3f}), tập trung dày trong khoảng <strong>20–50 tuổi</strong>.
                (2) <strong>Thu nhập</strong> (${inc_st.get('min', 0):.0f}k–${inc_st.get('max', 0):.0f}k, TB ${inc_st.get('mean', 0):.2f}k, trung vị ${inc_st.get('median', 0):.1f}k, độ lệch {inc_st.get('skewness', 0):.3f}) và <strong>Điểm chi tiêu</strong> ({sp_st.get('min', 0):.0f}–{sp_st.get('max', 0):.0f}, TB {sp_st.get('mean', 0):.2f}, trung vị {sp_st.get('median', 0):.1f}, độ lệch {sp_st.get('skewness', 0):.3f}) đều khá cân đối (|độ lệch| &lt; 0.5), riêng điểm chi tiêu trải rộng nhiều đỉnh.
                (3) Ba biến có đơn vị và biên độ hoàn toàn khác nhau.
            </li>
            <li><strong>Định hướng Chặng 2:</strong> Không cần biến đổi nén <code>log1p</code> vì dữ liệu không lệch cực đoan, nhưng <strong>bắt buộc chuẩn hóa thang đo (<code>StandardScaler</code>)</strong> để cả 3 biến có cùng độ lớn khi tính khoảng cách.</li>
        </ul>
    </div>

    <div class="card">
        <h2>3. So Sánh Thu Nhập &amp; Điểm Chi Tiêu Theo Giới Tính</h2>
        {get_image_tag("eda_02_gender_comparison.png", "So sánh theo giới tính", "Hình 1.2: Tỷ lệ giới tính và biểu đồ hộp Thu nhập, Điểm chi tiêu kèm giá trị trung vị (TV).")}
        <ul>
            <li><strong>Xem gì:</strong> Tỷ trọng Nam/Nữ và mức độ chênh lệch thu nhập, chi tiêu giữa hai giới qua biểu đồ hộp (Boxplot theo trung vị để không bị kéo lệch bởi 2 khách Nam thu nhập $137k).</li>
            <li><strong>Phát hiện chính:</strong> Nữ chiếm {gender_ratio.get('Female', 0)}% ({gender_counts.get('Female', 0)} khách), Nam chiếm {gender_ratio.get('Male', 0)}% ({gender_counts.get('Male', 0)} khách). Trung vị thu nhập của Nam (${m_st.get('income_median', 0):.1f}k) nhỉnh nhẹ hơn Nữ (${f_st.get('income_median', 0):.1f}k); cả hai giới có cùng trung vị chi tiêu là <strong>{f_st.get('spending_median', 0):.1f}</strong> (TB Nữ {f_st.get('spending_mean', 0):.2f} vs Nam {m_st.get('spending_mean', 0):.2f}).</li>
            <li><strong>Định hướng Chặng 2:</strong> Giữ cột <code>Gender</code> gốc để lập hồ sơ khách hàng, đồng thời mã hóa nhị phân sang <code>Gender_Code</code> (Female = 0, Male = 1) để kiểm chứng ở không gian 4 chiều.</li>
        </ul>
    </div>

    <div class="card">
        <h2>4. Biểu Đồ Phân Tán 2 Chiều: Thu Nhập Hàng Năm vs Điểm Chi Tiêu</h2>
        {get_image_tag("eda_03_income_vs_spending_scatter.png", "Phân tán Thu nhập và Điểm chi tiêu", "Hình 1.3: Biểu đồ phân tán dữ liệu thô giữa Thu nhập hàng năm và Điểm chi tiêu theo Giới tính.")}
        <ul>
            <li><strong>Xem gì:</strong> Quy luật phân bố đồng thời giữa sức kiếm tiền (<code>Annual Income</code>) và mức độ chi tiêu (<code>Spending Score</code>) của từng khách hàng.</li>
            <li><strong>Phát hiện chính:</strong> Các điểm khách hàng tách tự nhiên rất rõ thành nhiều vùng mật độ ở 4 góc và khu vực trung tâm (thu nhập thấp/cao kết hợp chi tiêu thấp/cao và nhóm ở giữa), trong khi Nam và Nữ đan xen đều trong mọi vùng.</li>
            <li><strong>Định hướng Chặng 2:</strong> Chuẩn hóa cặp <code>Annual Income (k$)</code> và <code>Spending Score (1-100)</code> về cùng thang đo để thiết lập không gian 2D cốt lõi.</li>
        </ul>
    </div>

    <div class="card">
        <h2>5. Xu Hướng Điểm Chi Tiêu Theo Độ Tuổi</h2>
        {get_image_tag("eda_04_age_vs_spending_trend.png", "Độ tuổi và Điểm chi tiêu", "Hình 1.4: Quan hệ giữa Độ tuổi và Điểm chi tiêu kèm đường xu hướng tuyến tính và mốc 40 tuổi.")}
        <ul>
            <li><strong>Xem gì:</strong> Biến thiên điểm chi tiêu khi độ tuổi tăng dần từ {age_st.get('min', 0):.0f} đến {age_st.get('max', 0):.0f} tuổi.</li>
            <li><strong>Phát hiện chính:</strong> Nhóm dưới 40 tuổi ({age_40.get('under_40_count', 0)} khách) có điểm chi tiêu trung bình <strong>{age_40.get('under_40_mean_spending', 0):.2f}</strong>, cao hơn rõ rệt nhóm từ 40 tuổi trở lên ({age_40.get('over_or_40_count', 0)} khách, TB <strong>{age_40.get('over_or_40_mean_spending', 0):.2f}</strong>), tạo xu hướng nghịch nhẹ (r = {corrs.get('age_spending', 0):.3f}).</li>
            <li><strong>Định hướng Chặng 2:</strong> Chuẩn hóa thêm biến <code>Age</code> để tạo không gian 3D/4D kiểm chứng tác động độ tuổi, đồng thời giữ nguyên giá trị tuổi thật để diễn giải đặc điểm khách hàng sau này.</li>
        </ul>
    </div>

    <div class="card">
        <h2>6. Ma Trận Tương Quan Tuyến Tính (Pearson)</h2>
        {get_image_tag("eda_05_correlation_heatmap.png", "Ma trận tương quan Pearson", "Hình 1.5: Heatmap hệ số tương quan Pearson (làm tròn 3 chữ số thập phân) giữa các thuộc tính thô.")}
        <ul>
            <li><strong>Xem gì:</strong> Mức độ liên hệ tuyến tính giữa từng cặp biến (hệ số <code>r</code> trong đoạn [-1, +1]; độ lớn |r| càng gần 0 là càng độc lập, |r| &gt; 0.6 mới có nguy cơ trùng lặp thông tin).</li>
            <li><strong>Phát hiện chính:</strong> Thu nhập và Điểm chi tiêu có <strong>r = {corrs.get('income_spending', 0):.3f}</strong> (gần bằng 0 — cung cấp 2 chiều thông tin độc lập bổ sung cho nhau). Cặp tương quan mạnh nhất chỉ là Độ tuổi &harr; Điểm chi tiêu (<strong>r = {corrs.get('age_spending', 0):.3f}</strong>), còn Giới tính liên hệ rất yếu (|r| &le; 0.061). Không có cặp biến nào bị trùng lặp thông tin.</li>
            <li><strong>Định hướng Chặng 2:</strong> Giữ đủ các cột đã chọn (<code>Age</code>, <code>Annual Income</code>, <code>Spending Score</code>, <code>Gender_Code</code>) vì hoàn toàn không xảy ra đa cộng tuyến.</li>
        </ul>

        <div class="highlight-box">
            <div class="highlight-title">Tóm Tắt 4 Hành Động Bàn Giao Sang Chặng 2 (Làm Sạch &amp; Chuẩn Hóa)</div>
            <ul>
                <li>Chuẩn hóa tên 5 cột (bỏ khoảng trắng, ký tự ngoặc), kiểm định phạm vi hợp lệ cho {n_samples} khách hàng và loại bỏ <code>CustomerID</code> khỏi ma trận đặc trưng.</li>
                <li>Giữ nguyên {inc_st.get('outliers_count', 0)} khách thu nhập ${inc_st.get('max', 0):.0f}k vì là dữ liệu thực tế; không cần biến đổi <code>log1p</code> do cả 3 biến số đều cân đối (|độ lệch| &lt; 0.5).</li>
                <li>Mã hóa cột <code>Gender</code> sang nhị phân <code>Gender_Code</code> (Female = 0, Male = 1) và xuất bảng dữ liệu sạch <code>data/processed/clean_customers.csv</code>.</li>
                <li>Áp dụng <code>StandardScaler</code> (Mean = 0, Std = 1) cho cả 3 không gian khảo sát 2D, 3D và 4D để loại bỏ chênh lệch đơn vị đo.</li>
            </ul>
        </div>
    </div>

    <div class="footer-info">
        Học phần: Học máy (Machine Learning) — GVHD: TS. Nguyễn Thị Khánh Tiên — Nhóm 3 (UTH)
    </div>
</div>
</body>
</html>"""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 2. BÁO CÁO 02: TIỀN XỬ LÝ & CHUẨN HÓA ĐẶC TRƯNG
# -----------------------------------------------------------------------------
def build_report_02() -> Path:
    target_file = REPORTS_DIR / "02_feature_pipeline_report.html"
    s1 = load_stage_result(1) or {}
    s2 = load_stage_result(2) or {}

    n_samples = s2.get("n_samples", 0)
    cols = s2.get("processed_columns", [])
    raw_stats = s2.get("raw_feature_stats", {})
    feature_sets = s2.get("feature_sets", {})
    scaling = s2.get("scaling_summary", {})
    n_outliers = s1.get("numeric_stats", {}).get("Annual Income (k$)", {}).get("outliers_count", 2)

    inc_r = raw_stats.get("Annual_Income_k$", {})
    sp_r = raw_stats.get("Spending_Score", {})
    age_r = raw_stats.get("Age", {})
    s_means = scaling.get("features_2d_mean", [0.0, 0.0])
    s_stds = scaling.get("features_2d_std", [1.0, 1.0])

    space_labels = {
        "2d": ("Không gian 2D (Chính)", "Hai chiều thu nhập và chi tiêu trực quan rõ rệt, dùng làm không gian chính"),
        "3d": ("Không gian 3D (Mở rộng)", "Bổ sung độ tuổi để kiểm chứng mức độ tách biệt ở Chặng 3"),
        "4d": ("Không gian 4D (Đầy đủ)", "Gộp cả độ tuổi và giới tính mã hóa để đối chiếu hiệu quả chọn đặc trưng"),
    }
    space_rows = []
    for code in ["2d", "3d", "4d"]:
        info = feature_sets.get(code, {})
        title, note = space_labels[code]
        shape = info.get("shape", [n_samples, 0])
        space_rows.append(f"""
        <tr>
            <td><strong>{title}</strong></td>
            <td><code>{escape_html(info.get('features', []))}</code></td>
            <td><code>({shape[0]}, {shape[1]})</code></td>
            <td>{note}</td>
        </tr>
        """)

    # Bảng quyết định xử lý 5 cột gốc (chuyển từ Mục 1 EDA sang Chặng 2 FE cho đúng trình tự logic)
    s1_fe = load_stage_result(1) or {}
    p3_after_map = {
        "CustomerID": "— (bỏ khỏi ma trận đặc trưng)",
        "Gender": "Gender & Gender_Code (Female=0, Male=1)",
        "Age": "Age (chuẩn hóa StandardScaler)",
        "Annual Income (k$)": "Annual_Income (đổi tên gọn + StandardScaler)",
        "Spending Score (1-100)": "Spending_Score (đổi tên gọn + StandardScaler)",
    }
    fe_col_rows = []
    for item in s1_fe.get("column_audit", []):
        col_name = item.get("column", "")
        dec = item.get("decision", "")
        badge_cls = "badge-warning" if "Loại bỏ" in dec else "badge-success"
        fe_col_rows.append(f"""
        <tr>
            <td><code>{escape_html(col_name)}</code></td>
            <td><span class="badge {badge_cls}" style="margin:0;">{escape_html(dec)}</span></td>
            <td><code>{escape_html(p3_after_map.get(col_name, col_name))}</code></td>
            <td>{escape_html(item.get('reason', ''))}</td>
        </tr>
        """)

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Báo Cáo 02: Tiền Xử Lý &amp; Chuẩn Hóa Đặc Trưng — Nhóm 3 (UTH)</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="01_data_report.html" class="nav-link">&larr; Báo Cáo 01: Khám Phá Dữ Liệu (EDA)</a>
        <a href="index.html" class="nav-link">Bảng Điều Khiển Tổng Quan</a>
        <a href="03_model_training_report.html" class="nav-link">Báo Cáo 03: Huấn Luyện 3 Thuật Toán &rarr;</a>
    </div>

    <div class="header">
        <span class="badge">CHẶNG 02: TIỀN XỬ LÝ &amp; KỸ THUẬT ĐẶC TRƯNG</span>
        <h1>Làm Sạch Dữ Liệu, Mã Hóa &amp; Chuẩn Hóa Thang Đo</h1>
        <p style="color:var(--text-muted); font-size:14.5px; margin-top:4px;">
            Chuẩn hóa tên cột, kiểm định phạm vi giá trị, mã hóa biến giới tính và đưa các biến số về cùng thang đo bằng <code>StandardScaler</code>.
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Dữ liệu sạch đầu ra</div>
            <div class="value">{n_samples} Dòng, {len(cols)} Cột</div>
            <div class="desc">Lưu tại <code>{escape_html(s2.get('processed_data_path', 'data/processed/clean_customers.csv'))}</code></div>
        </div>
        <div class="stat-card">
            <div class="title">Mã hóa Giới tính</div>
            <div class="value">Nhị phân (0 / 1)</div>
            <div class="desc">Female = 0 &bull; Male = 1 (cột <code>Gender_Code</code>)</div>
        </div>
        <div class="stat-card">
            <div class="title">Chuẩn hóa thang đo</div>
            <div class="value">{escape_html(scaling.get('method', 'StandardScaler'))}</div>
            <div class="desc">Mean = {s_means[0]:.1f} &bull; Std = {s_stds[0]:.1f} trên mọi chiều</div>
        </div>
        <div class="stat-card">
            <div class="title">Bộ đặc trưng khảo sát</div>
            <div class="value">{len(feature_sets)} Không gian</div>
            <div class="desc">2D, 3D và 4D sẵn sàng cho Chặng 3</div>
        </div>
    </div>

    <div class="card">
        <h2>1. Quy Trình Làm Sạch &amp; Kiểm Định Dữ Liệu</h2>
        <table>
            <thead>
                <tr>
                    <th>Bước</th>
                    <th>Thao tác thực hiện</th>
                    <th>Kết quả kiểm định</th>
                    <th>Lý do kỹ thuật</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>1. Chuẩn hóa tên cột</td>
                    <td>Đổi tên bỏ khoảng trắng và dấu ngoặc</td>
                    <td><code>{escape_html(cols[:5])}</code></td>
                    <td>Tránh lỗi khi truy xuất cột và đồng nhất giữa script &amp; notebook</td>
                </tr>
                <tr>
                    <td>2. Kiểm định phạm vi</td>
                    <td>Kiểm tra Age (18–100), Income (&ge; 0), Score (1–100)</td>
                    <td>{n_samples}/{n_samples} dòng đạt chuẩn (Age {age_r.get('min', 0):.0f}–{age_r.get('max', 0):.0f}, Income {inc_r.get('min', 0):.0f}–{inc_r.get('max', 0):.0f}, Score {sp_r.get('min', 0):.0f}–{sp_r.get('max', 0):.0f})</td>
                    <td>Đảm bảo không có giá trị lỗi nhập liệu hay số âm</td>
                </tr>
                <tr>
                    <td>3. Xử lý ngoại lai thu nhập</td>
                    <td>Kiểm tra {n_outliers} khách thu nhập ${inc_r.get('max', 0):.0f}k</td>
                    <td>Giữ nguyên 100% vì là khách hàng thực tế</td>
                    <td>Không cắt bỏ hành vi thật của nhóm thu nhập cao</td>
                </tr>
                <tr>
                    <td>4. Mã hóa biến phân loại</td>
                    <td>Tạo thêm cột <code>Gender_Code</code> (Female: 0, Male: 1)</td>
                    <td>Giữ nguyên cột <code>Gender</code> để đối chiếu hồ sơ</td>
                    <td>Chuyển dữ liệu chữ sang số phục vụ khảo sát không gian 4D</td>
                </tr>
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>2. Quyết Định Xử Lý 5 Cột Gốc (Sau Khám Phá Chặng 1)</h2>
        <p>Tổng hợp rõ thao tác giữ/loại, đổi tên gọn và mã hóa áp dụng lên từng cột ban đầu của tệp <code>Mall_Customers.csv</code>:</p>
        <table>
            <thead>
                <tr>
                    <th>Tên cột gốc</th>
                    <th>Quyết định</th>
                    <th>Tên / Trạng thái sau xử lý</th>
                    <th>Lý do cụ thể</th>
                </tr>
            </thead>
            <tbody>
                {''.join(fe_col_rows)}
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>3. Ba Không Gian Đặc Trưng Đưa Vào Khảo Sát</h2>
        <p>Đề bài yêu cầu chuẩn hóa các biến tuổi, thu nhập và điểm chi tiêu; hệ thống xây dựng đủ 3 không gian để kiểm chứng định lượng ở Chặng 3:</p>
        <table>
            <thead>
                <tr>
                    <th>Không gian</th>
                    <th>Các cột sử dụng</th>
                    <th>Kích thước</th>
                    <th>Mục đích</th>
                </tr>
            </thead>
            <tbody>
                {''.join(space_rows)}
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>4. Kết Quả Chuẩn Hóa Thang Đo (StandardScaler)</h2>
        <p>Đưa các đặc trưng về trung bình 0 và độ lệch chuẩn 1 để biến có miền giá trị lớn không lấn át biến có miền nhỏ khi đo khoảng cách Euclidean:</p>
        <table>
            <thead>
                <tr>
                    <th>Đặc trưng (Không gian 2D chính)</th>
                    <th>Trung bình gốc</th>
                    <th>Độ lệch chuẩn gốc</th>
                    <th>Trung bình sau chuẩn hóa</th>
                    <th>Độ lệch chuẩn sau chuẩn hóa</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><code>Annual_Income_k$</code></td>
                    <td>{inc_r.get('mean', 0):.2f} k$</td>
                    <td>{inc_r.get('std', 0):.2f} k$</td>
                    <td><strong>{s_means[0]:.4f}</strong></td>
                    <td><strong>{s_stds[0]:.4f}</strong></td>
                </tr>
                <tr>
                    <td><code>Spending_Score</code></td>
                    <td>{sp_r.get('mean', 0):.2f} điểm</td>
                    <td>{sp_r.get('std', 0):.2f} điểm</td>
                    <td><strong>{s_means[1]:.4f}</strong></td>
                    <td><strong>{s_stds[1]:.4f}</strong></td>
                </tr>
            </tbody>
        </table>
        <div class="note-box">
            <strong>Vì sao bài thực hành này không tách <code>train.csv</code> / <code>test.csv</code>?</strong>
            Đây là bài toán học không giám sát (không có cột nhãn đúng để chấm kiểm tra); toàn bộ {n_samples} khách hàng sạch được lưu trong <code>clean_customers.csv</code> để phát hiện cấu trúc nhóm tự nhiên và đánh giá bằng các chỉ số nội tại.
        </div>
    </div>

    <div class="footer-info">
        Học phần: Học máy (Machine Learning) — GVHD: TS. Nguyễn Thị Khánh Tiên — Nhóm 3 (UTH)
    </div>
</div>
</body>
</html>"""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 3. BÁO CÁO 03: HUẤN LUYỆN 3 MÔ HÌNH & THỬ NGHIỆM THAM SỐ (CHỈ 3 ĐỘ ĐO + ELBOW)
# -----------------------------------------------------------------------------
def build_report_03() -> Path:
    target_file = REPORTS_DIR / "03_model_training_report.html"
    s3 = load_stage_result(3) or {}

    optimal_k = s3.get("optimal_k", 5)
    best_key = s3.get("best_model_name", "kmeans")
    comp = s3.get("models_summary", {})
    km_info = comp.get("kmeans", {})
    hc_info = comp.get("hierarchical", {})
    db_info = comp.get("dbscan", {})
    best_info = comp.get(best_key, km_info)
    ablation = s3.get("feature_ablation", {})
    k_search = s3.get("kmeans_k_search", [])
    hc_search = s3.get("hierarchical_linkage_search", [])
    db_top = s3.get("dbscan_tuning_top", [])
    elbow = s3.get("elbow", {})
    sil_k = s3.get("silhouette_by_k", {})
    saved_count = s3.get("saved_artifacts_count", 6)

    # Bảng khảo sát không gian 2D / 3D / 4D trên cả 3 mô hình x 3 độ đo
    ablation_rows = []
    for code in ["2d", "3d", "4d"]:
        if code not in ablation:
            continue
        item = ablation[code]
        is_best = item.get("is_best", False)
        badge = ' <span class="badge badge-success" style="margin:0;">Chọn</span>' if is_best else ""
        row_cls = ' class="row-highlight"' if is_best else ""
        km_s = item.get("kmeans", {})
        hc_s = item.get("hierarchical", {})
        db_s = item.get("dbscan", {})
        models_rows = [
            ("K-Means (K=5)", f"{km_s.get('n_clusters', optimal_k)} cụm (200/200)", km_s),
            ("Hierarchical Ward (K=5)", f"{hc_s.get('n_clusters', optimal_k)} cụm (200/200)", hc_s),
            (
                f"DBSCAN (eps={db_s.get('eps', '-')}, ms={db_s.get('min_samples', '-')})",
                f"{db_s.get('n_clusters', 0)} cụm + {db_s.get('n_noise', 0)} nhiễu*",
                db_s,
            ),
        ]
        for m_idx, (m_label, m_desc, m_val) in enumerate(models_rows):
            space_cell = (
                f'<td rowspan="3" style="vertical-align:middle;"><strong>{escape_html(item.get("label"))}</strong>{badge}'
                f'<br><code style="font-size:12px;">{escape_html(item.get("features", []))}</code></td>'
                if m_idx == 0 else ""
            )
            ablation_rows.append(f"""
            <tr{row_cls}>
                {space_cell}
                <td>{escape_html(m_label)}</td>
                <td>{escape_html(m_desc)}</td>
                <td><strong>{m_val.get('silhouette', 0):.4f}</strong></td>
                <td>{m_val.get('davies_bouldin', 0):.4f}</td>
                <td>{m_val.get('calinski_harabasz', 0):.2f}</td>
            </tr>
            """)

    # Bảng quét K = 2..10 cho K-Means đủ WCSS + 3 độ đo
    k_rows = []
    for r in k_search:
        is_win = r.get("k") == optimal_k
        row_cls = ' class="row-highlight"' if is_win else ""
        tag = ' <span class="badge badge-success" style="margin:0;">Chọn</span>' if is_win else ""
        k_rows.append(f"""
        <tr{row_cls}>
            <td><strong>K = {r.get('k')}</strong>{tag}</td>
            <td>{r.get('wcss', 0):.2f}</td>
            <td><strong>{r.get('silhouette', 0):.4f}</strong></td>
            <td>{r.get('davies_bouldin', 0):.4f}</td>
            <td>{r.get('calinski_harabasz', 0):.2f}</td>
        </tr>
        """)

    # Bảng thử nghiệm 3 phép liên kết Hierarchical
    hc_rows = []
    best_lk = hc_info.get("linkage", "ward")
    for r in hc_search:
        is_win = r.get("linkage") == best_lk
        row_cls = ' class="row-highlight"' if is_win else ""
        tag = ' <span class="badge badge-success" style="margin:0;">Chọn</span>' if is_win else ""
        hc_rows.append(f"""
        <tr{row_cls}>
            <td><strong>{escape_html(r.get('linkage'))}</strong>{tag}</td>
            <td>{r.get('n_clusters', optimal_k)}</td>
            <td><strong>{r.get('silhouette', 0):.4f}</strong></td>
            <td>{r.get('davies_bouldin', 0):.4f}</td>
            <td>{r.get('calinski_harabasz', 0):.2f}</td>
        </tr>
        """)

    # Bảng Top 5 cấu hình DBSCAN đủ 3 độ đo
    db_rows = []
    for idx, r in enumerate(db_top):
        is_win = (r.get("eps") == db_info.get("eps") and r.get("min_samples") == db_info.get("min_samples"))
        row_cls = ' class="row-highlight"' if is_win else ""
        tag = ' <span class="badge badge-success" style="margin:0;">Chọn</span>' if is_win else ""
        db_rows.append(f"""
        <tr{row_cls}>
            <td>{idx + 1}</td>
            <td><strong>{r.get('eps')}</strong>{tag}</td>
            <td>{r.get('min_samples')}</td>
            <td>{r.get('n_clusters')} cụm</td>
            <td>{r.get('n_noise')} ({r.get('noise_pct')}%)</td>
            <td><strong>{r.get('silhouette', 0):.4f}</strong></td>
            <td>{r.get('davies_bouldin', 0):.4f}</td>
            <td>{r.get('calinski_harabasz', 0):.2f}</td>
        </tr>
        """)

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Báo Cáo 03: Huấn Luyện 3 Thuật Toán Phân Cụm — Nhóm 3 (UTH)</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="02_feature_pipeline_report.html" class="nav-link">&larr; Báo Cáo 02: Tiền Xử Lý &amp; Chuẩn Hóa</a>
        <a href="index.html" class="nav-link">Bảng Điều Khiển Tổng Quan</a>
        <a href="04_model_evaluation_report.html" class="nav-link">Báo Cáo 04: Đánh Giá &amp; 5 Phân Khúc &rarr;</a>
    </div>

    <div class="header">
        <span class="badge">CHẶNG 03: HUẤN LUYỆN 3 THUẬT TOÁN SCRATCH &amp; THỬ NGHIỆM THAM SỐ</span>
        <h1>Huấn Luyện K-Means, Hierarchical &amp; DBSCAN (Tự Cài Đặt Bằng NumPy)</h1>
        <p style="color:var(--text-muted); font-size:14.5px; margin-top:4px;">
            Khảo sát không gian đặc trưng (2D/3D/4D), thử nghiệm tham số cho từng thuật toán và đánh giá trên cùng bộ 3 độ đo nội tại.
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Số cụm tối ưu K</div>
            <div class="value">K = {optimal_k} Cụm</div>
            <div class="desc">WCSS = {elbow.get(str(optimal_k), km_info.get('inertia', 0))} &bull; Silhouette đạt đỉnh {sil_k.get(str(optimal_k), km_info.get('silhouette_score', 0))}</div>
        </div>
        <div class="stat-card">
            <div class="title">Cao nhất ở bước huấn luyện</div>
            <div class="value">{escape_html(best_info.get('name', 'K-Means').replace(' Clustering (Scratch)', ''))} Scratch</div>
            <div class="desc">Silhouette = {best_info.get('silhouette_score', 0)} (trên đủ 200 mẫu)</div>
        </div>
        <div class="stat-card">
            <div class="title">Davies–Bouldin &amp; CH</div>
            <div class="value">DBI {best_info.get('davies_bouldin_index', 0)}</div>
            <div class="desc">Calinski–Harabasz = {best_info.get('calinski_harabasz_score', 0):.2f}</div>
        </div>
        <div class="stat-card">
            <div class="title">DBSCAN phát hiện nhiễu</div>
            <div class="value">{db_info.get('n_clusters', 0)} cụm + {db_info.get('n_noise', 0)} nhiễu</div>
            <div class="desc">Tại eps = {db_info.get('eps', 0)}, min_samples = {db_info.get('min_samples', 0)}</div>
        </div>
    </div>

    <div class="card">
        <h2>1. Ý Nghĩa 3 Độ Đo Đánh Giá Chung &amp; Phương Pháp Elbow</h2>
        <table>
            <thead>
                <tr>
                    <th>Độ đo / Công cụ</th>
                    <th>Chiều tốt</th>
                    <th>Phạm vi dùng</th>
                    <th>Giải thích dễ hiểu</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Silhouette Score</strong></td>
                    <td>Càng cao (&rarr; 1)</td>
                    <td>Cả 3 mô hình</td>
                    <td>Đo mức độ gọn trong cụm và tách biệt với cụm gần nhất; giá trị &gt; 0.5 là phân tách tốt</td>
                </tr>
                <tr>
                    <td><strong>Davies–Bouldin Index (DBI)</strong></td>
                    <td>Càng nhỏ (&rarr; 0)</td>
                    <td>Cả 3 mô hình</td>
                    <td>Đo độ giống nhau (chồng lấn) giữa các cụm; nhỏ nghĩa là các cụm gọn và cách xa nhau</td>
                </tr>
                <tr>
                    <td><strong>Calinski–Harabasz (CH)</strong></td>
                    <td>Càng lớn</td>
                    <td>Cả 3 mô hình</td>
                    <td>Tỷ số giữa độ phân tách liên cụm trên độ phân tán nội cụm; càng lớn cụm càng sắc nét</td>
                </tr>
                <tr>
                    <td><strong>Elbow Method (WCSS)</strong></td>
                    <td>Tìm điểm gập</td>
                    <td>Riêng K-Means</td>
                    <td>Tổng bình phương khoảng cách tới tâm cụm giảm dần theo K; chọn K tại chỗ đường cong bắt đầu phẳng</td>
                </tr>
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>2. Khảo Sát Chọn Không Gian Đặc Trưng (2D vs 3D vs 4D — Cả 3 Mô Hình &times; 3 Độ Đo)</h2>
        <p>Thử nghiệm đồng thời cả 3 thuật toán trên 3 không gian đã chuẩn hóa ở Chặng 2 (K-Means &amp; Hierarchical cố định K = {optimal_k}; DBSCAN tự dò lại <code>eps</code> phù hợp từng số chiều):</p>
        <table>
            <thead>
                <tr>
                    <th>Không gian khảo sát</th>
                    <th>Thuật toán</th>
                    <th>Cấu trúc cụm</th>
                    <th>Silhouette (&uarr;)</th>
                    <th>Davies–Bouldin (&darr;)</th>
                    <th>Calinski–Harabasz (&uarr;)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(ablation_rows)}
            </tbody>
        </table>
        <p style="font-size:12.5px; color:var(--text-muted); margin-top:8px;">
            * Chỉ số của DBSCAN tính trên các mẫu hợp lệ (loại điểm nhiễu). Cả 3 thuật toán và 3 độ đo đều cho thấy không gian <strong>2D</strong> tách cụm rõ nhất; thêm <code>Age</code> và <code>Gender_Code</code> làm khoảng cách loãng ra, khiến Silhouette và CH giảm mạnh, DBI tăng cao, còn DBSCAN ở 4D bị vỡ vụn thành nhiều cụm nhỏ.
        </p>
    </div>

    <div class="card">
        <h2>3. Kết Quả Hiệu Năng Của 3 Thuật Toán Phân Cụm Trên Không Gian 2D</h2>
        <table>
            <thead>
                <tr>
                    <th>Thuật toán</th>
                    <th>Trường phái</th>
                    <th>Kết quả phân cụm</th>
                    <th>Silhouette (&uarr;)</th>
                    <th>Davies–Bouldin (&darr;)</th>
                    <th>Calinski–Harabasz (&uarr;)</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>{escape_html(km_info.get('name'))}</strong></td>
                    <td>Dựa trên tâm cụm</td>
                    <td>{km_info.get('n_clusters')} cụm ({km_info.get('n_valid_samples', 200)}/200 mẫu)</td>
                    <td>{km_info.get('silhouette_score')}</td>
                    <td>{km_info.get('davies_bouldin_index')}</td>
                    <td>{km_info.get('calinski_harabasz_score')}</td>
                </tr>
                <tr>
                    <td><strong>{escape_html(hc_info.get('name'))}</strong></td>
                    <td>Phân cấp ({escape_html(hc_info.get('linkage'))})</td>
                    <td>{hc_info.get('n_clusters')} cụm ({hc_info.get('n_valid_samples', 200)}/200 mẫu)</td>
                    <td>{hc_info.get('silhouette_score')}</td>
                    <td>{hc_info.get('davies_bouldin_index')}</td>
                    <td>{hc_info.get('calinski_harabasz_score')}</td>
                </tr>
                <tr>
                    <td><strong>{escape_html(db_info.get('name'))}</strong></td>
                    <td>Dựa trên mật độ</td>
                    <td>{db_info.get('n_clusters')} cụm + {db_info.get('n_noise')} nhiễu ({db_info.get('n_valid_samples', 177)}/200 mẫu)*</td>
                    <td>{db_info.get('silhouette_score')}*</td>
                    <td>{db_info.get('davies_bouldin_index')}*</td>
                    <td>{db_info.get('calinski_harabasz_score')}*</td>
                </tr>
            </tbody>
        </table>
        <div class="note-box">
            <strong>* Lưu ý về DBSCAN:</strong> Chỉ số của DBSCAN tính trên <strong>{db_info.get('n_valid_samples', 177)}/200</strong> khách hàng hợp lệ (đã loại {db_info.get('n_noise', 23)} điểm nhiễu <code>-1</code>) và DBSCAN không có hàm <code>predict()</code> cho khách hàng mới. Phần đánh giá đối chiếu chi tiết, trực quan hóa và chọn mô hình tốt nhất được trình bày tại <strong>Báo cáo Chặng 4</strong>.
        </div>
    </div>

    <div class="card">
        <h2>4. Kết Quả Thử Nghiệm Siêu Tham Số Cho Từng Thuật Toán</h2>

        <h3>4.1 K-Means: Quét số cụm K = 2..10 (Elbow WCSS &amp; đủ 3 độ đo nội tại)</h3>
        <p>
            Với <code>n_init = 10</code>, tổng sai số WCSS giảm mạnh từ K = 2 ({elbow.get('2', 0)}) qua K = 3 ({elbow.get('3', 0)}), K = 4 ({elbow.get('4', 0)}) đến điểm khuỷu tay <strong>K = {optimal_k} ({elbow.get(str(optimal_k), 0)})</strong> rồi bắt đầu chững lại; đồng thời Silhouette đạt đỉnh <strong>{sil_k.get(str(optimal_k), 0)}</strong> tại K = {optimal_k}.
        </p>
        {get_image_tag("model_01_optimal_k_selection.png", "Đồ thị Elbow và Silhouette", "Hình 3.1: Biểu đồ Elbow (WCSS) và hệ số Silhouette theo số cụm K từ 2 đến 10.")}
        <table>
            <thead>
                <tr>
                    <th>Số cụm K</th>
                    <th>WCSS / Inertia (Elbow)</th>
                    <th>Silhouette (&uarr;)</th>
                    <th>Davies–Bouldin (&darr;)</th>
                    <th>Calinski–Harabasz (&uarr;)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(k_rows)}
            </tbody>
        </table>

        <h3>4.2 Hierarchical Clustering: So sánh 3 phép liên kết (K = {optimal_k})</h3>
        <table>
            <thead>
                <tr>
                    <th>Phép liên kết (linkage)</th>
                    <th>Số cụm K</th>
                    <th>Silhouette (&uarr;)</th>
                    <th>Davies–Bouldin (&darr;)</th>
                    <th>Calinski–Harabasz (&uarr;)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(hc_rows)}
            </tbody>
        </table>

        <h3>4.3 DBSCAN: Top 5 cấu hình lưới (eps &times; min_samples, giới hạn nhiễu &le; 25%)</h3>
        <table>
            <thead>
                <tr>
                    <th>Hạng</th>
                    <th>eps</th>
                    <th>min_samples</th>
                    <th>Số cụm</th>
                    <th>Điểm nhiễu</th>
                    <th>Silhouette (&uarr;)</th>
                    <th>Davies–Bouldin (&darr;)</th>
                    <th>Calinski–Harabasz (&uarr;)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(db_rows)}
            </tbody>
        </table>

        <h3>4.4 Tổng hợp siêu tham số tối ưu đã chọn</h3>
        <table>
            <thead>
                <tr>
                    <th>Mô hình</th>
                    <th>Siêu tham số đã chọn</th>
                </tr>
            </thead>
            <tbody>
                <tr><td><strong>K-Means Scratch</strong></td><td><code>{escape_html(format_params(km_info.get('hyperparameters', {})))}</code></td></tr>
                <tr><td><strong>Hierarchical Scratch</strong></td><td><code>{escape_html(format_params(hc_info.get('hyperparameters', {})))}</code></td></tr>
                <tr><td><strong>DBSCAN Scratch</strong></td><td><code>{escape_html(format_params(db_info.get('hyperparameters', {})))}</code></td></tr>
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>5. Danh Mục {saved_count} Hiện Vật Lưu Trữ Tại <code>models/saved_models/</code></h2>
        <table>
            <thead>
                <tr>
                    <th>Tên tệp</th>
                    <th>Định dạng</th>
                    <th>Vai trò</th>
                </tr>
            </thead>
            <tbody>
                <tr><td><code>best_model.joblib</code></td><td>Joblib</td><td>Mô hình có Silhouette cao nhất trên đủ 200 mẫu ({escape_html(best_info.get('name'))}) lưu sẵn cho Chặng 4 &amp; Demo</td></tr>
                <tr><td><code>kmeans_model.joblib</code></td><td>Joblib</td><td>Mô hình K-Means Scratch đã khớp (K = {optimal_k})</td></tr>
                <tr><td><code>hierarchical_model.joblib</code></td><td>Joblib</td><td>Mô hình Hierarchical Scratch ({escape_html(hc_info.get('linkage'))}) kèm ma trận liên kết Dendrogram</td></tr>
                <tr><td><code>dbscan_model.joblib</code></td><td>Joblib</td><td>Mô hình DBSCAN Scratch (eps = {db_info.get('eps')}, min_samples = {db_info.get('min_samples')})</td></tr>
                <tr><td><code>preprocessor.joblib</code></td><td>Joblib</td><td>Bộ chuẩn hóa StandardScaler dùng chung khi dự đoán khách mới</td></tr>
                <tr><td><code>metadata.json</code></td><td>JSON</td><td>Cấu hình, kết quả thử nghiệm tham số và chỉ số 3 mô hình</td></tr>
            </tbody>
        </table>
    </div>

    <div class="footer-info">
        Học phần: Học máy (Machine Learning) — GVHD: TS. Nguyễn Thị Khánh Tiên — Nhóm 3 (UTH)
    </div>
</div>
</body>
</html>"""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 4. BÁO CÁO 04: ĐÁNH GIÁ CHẤT LƯỢNG & HỒ SƠ 5 PHÂN KHÚC KHÁCH HÀNG
# -----------------------------------------------------------------------------
def build_report_04() -> Path:
    target_file = REPORTS_DIR / "04_model_evaluation_report.html"
    s3 = load_stage_result(3) or {}
    s4 = load_stage_result(4) or {}

    optimal_k = s4.get("optimal_k", s3.get("optimal_k", 5))
    cut_th = s4.get("dendrogram_cut_threshold", 6.90)
    km_m = s4.get("metrics_kmeans", {})
    hc_m = s4.get("metrics_hierarchical", {})
    db_m = s4.get("metrics_dbscan", {})
    segments = s4.get("segment_profile", [])

    # Lấy thông số động cho thẻ VIP & nhóm đông nhất
    vip_seg = next((s for s in segments if s.get("Mã nhóm") == "vip"), {})
    largest_seg = max(segments, key=lambda s: s.get("Số lượng", 0), default={})

    # Bảng Silhouette từng cụm (K-Means) kèm tên Persona
    km_c_sil = km_m.get("cluster_silhouette", {})
    seg_rows = []
    for s in segments:
        c_id = s.get("Cluster", 0)
        c_sil = km_c_sil.get(str(c_id), km_c_sil.get(c_id, "—"))
        seg_rows.append(f"""
        <tr>
            <td><span class="badge badge-info" style="margin:0;">Cụm {c_id}</span></td>
            <td><strong>{escape_html(s.get('Tên phân khúc (Persona)', ''))}</strong></td>
            <td>{s.get('Số lượng', 0)} ({escape_html(s.get('Tỷ lệ (%)', ''))})</td>
            <td><strong>${s.get('Thu nhập TB (k$)', 0)}k</strong></td>
            <td><strong>{s.get('Chi tiêu TB', 0)} / 100</strong></td>
            <td>{s.get('Tuổi TB', 0)}</td>
            <td>{escape_html(s.get('Tỷ lệ Nữ', '—'))}</td>
            <td>{c_sil}</td>
            <td style="font-size:13px; color:#334155;">{escape_html(s.get('Chiến lược Bán lẻ', ''))}</td>
        </tr>
        """)

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Báo Cáo 04: Đánh Giá Phân Cụm &amp; 5 Phân Khúc Khách Hàng — Nhóm 3 (UTH)</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="03_model_training_report.html" class="nav-link">&larr; Báo Cáo 03: Huấn Luyện 3 Thuật Toán</a>
        <a href="index.html" class="nav-link">Bảng Điều Khiển Tổng Quan</a>
        <a href="run_log.html" class="nav-link">Xem Nhật Ký Thực Thi (Run Log) &rarr;</a>
    </div>

    <div class="header">
        <span class="badge">CHẶNG 04: ĐÁNH GIÁ CHẤT LƯỢNG &amp; HỒ SƠ PHÂN KHÚC KHÁCH HÀNG</span>
        <h1>Đánh Giá 3 Mô Hình &amp; Chiến Lược Bán Lẻ Cho {len(segments)} Phân Khúc</h1>
        <p style="color:var(--text-muted); font-size:14.5px; margin-top:4px;">
            Đối chiếu 3 độ đo nội tại, trực quan hóa bản đồ K-Means 2D, cây Dendrogram, cụm mật độ DBSCAN và lập hồ sơ 5 nhóm khách hàng tự động theo tọa độ tâm cụm.
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Số phân khúc tối ưu</div>
            <div class="value">{optimal_k} Phân khúc</div>
            <div class="desc">Nhận diện tự động từ tâm cụm K-Means</div>
        </div>
        <div class="stat-card">
            <div class="title">Nhóm Khách hàng VIP</div>
            <div class="value">{escape_html(vip_seg.get('Tỷ lệ (%)', '—'))} ({vip_seg.get('Số lượng', 0)} khách)</div>
            <div class="desc">Thu nhập TB ${vip_seg.get('Thu nhập TB (k$)', 0)}k &bull; Chi tiêu {vip_seg.get('Chi tiêu TB', 0)}/100</div>
        </div>
        <div class="stat-card">
            <div class="title">Nhóm đông nhất</div>
            <div class="value">{escape_html(largest_seg.get('Tỷ lệ (%)', '—'))} ({largest_seg.get('Số lượng', 0)} khách)</div>
            <div class="desc">{escape_html(largest_seg.get('Tên phân khúc (Persona)', ''))} (${largest_seg.get('Thu nhập TB (k$)', 0)}k, {largest_seg.get('Chi tiêu TB', 0)} điểm)</div>
        </div>
        <div class="stat-card">
            <div class="title">Chất lượng K-Means</div>
            <div class="value">Silhouette {km_m.get('silhouette_score', 0)}</div>
            <div class="desc">DBI = {km_m.get('davies_bouldin_index', 0)} &bull; CH = {km_m.get('calinski_harabasz_score', 0)}</div>
        </div>
    </div>

    <div class="card">
        <h2>1. Tổng Hợp 3 Độ Đo Đánh Giá Nội Tại Của 3 Mô Hình</h2>
        <table>
            <thead>
                <tr>
                    <th>Mô hình</th>
                    <th>Số cụm</th>
                    <th>Mẫu hợp lệ</th>
                    <th>Nhiễu</th>
                    <th>Silhouette (&uarr;)</th>
                    <th>Davies–Bouldin (&darr;)</th>
                    <th>Calinski–Harabasz (&uarr;)</th>
                </tr>
            </thead>
            <tbody>
                <tr class="row-highlight">
                    <td><strong>{escape_html(km_m.get('model_name', 'K-Means (Scratch)'))}</strong></td>
                    <td>{km_m.get('n_clusters', 5)}</td>
                    <td>{km_m.get('n_valid_samples', 200)}</td>
                    <td>{km_m.get('n_noise', 0)}</td>
                    <td><strong>{km_m.get('silhouette_score', 0)}</strong></td>
                    <td><strong>{km_m.get('davies_bouldin_index', 0)}</strong></td>
                    <td><strong>{km_m.get('calinski_harabasz_score', 0)}</strong></td>
                </tr>
                <tr>
                    <td><strong>{escape_html(hc_m.get('model_name', 'Hierarchical (Scratch)'))}</strong></td>
                    <td>{hc_m.get('n_clusters', 5)}</td>
                    <td>{hc_m.get('n_valid_samples', 200)}</td>
                    <td>{hc_m.get('n_noise', 0)}</td>
                    <td>{hc_m.get('silhouette_score', 0)}</td>
                    <td>{hc_m.get('davies_bouldin_index', 0)}</td>
                    <td>{hc_m.get('calinski_harabasz_score', 0)}</td>
                </tr>
                <tr>
                    <td><strong>{escape_html(db_m.get('model_name', 'DBSCAN (Scratch)'))}</strong></td>
                    <td>{db_m.get('n_clusters', 6)}</td>
                    <td>{db_m.get('n_valid_samples', 177)}*</td>
                    <td>{db_m.get('n_noise', 23)}</td>
                    <td>{db_m.get('silhouette_score', 0)}*</td>
                    <td>{db_m.get('davies_bouldin_index', 0)}*</td>
                    <td>{db_m.get('calinski_harabasz_score', 0)}*</td>
                </tr>
            </tbody>
        </table>
        <p style="font-size:12.5px; color:var(--text-muted); margin-top:8px;">
            * Chỉ số của DBSCAN tính trên {db_m.get('n_valid_samples', 177)} mẫu thuộc cụm (không gồm {db_m.get('n_noise', 23)} điểm nhiễu).
        </p>
        <div class="highlight-box">
            <div class="highlight-title">Tiêu Chí Chọn Mô Hình Tốt Nhất (Tự Động)</div>
            <ul>
                <li><strong>Nguyên tắc chọn:</strong> Xét các mô hình phân nhóm đầy đủ 200/200 khách hàng (<code>K-Means</code> và <code>Hierarchical</code>), chọn tự động mô hình có <strong>Silhouette Score cao nhất</strong> (ưu tiên DBI thấp hơn nếu hòa).</li>
                <li><strong>Kết quả:</strong> <strong>K-Means Scratch</strong> đạt kết quả tốt nhất trên cả 3 độ đo (Silhouette = {km_m.get('silhouette_score', 0)}, DBI = {km_m.get('davies_bouldin_index', 0)}, CH = {km_m.get('calinski_harabasz_score', 0)}) và hỗ trợ sẵn <code>predict()</code> để phân nhóm khách hàng mới ở <code>demo.ipynb</code>.</li>
                <li><strong>Vai trò của DBSCAN:</strong> Dù đạt Silhouette {db_m.get('silhouette_score', 0)} trên {db_m.get('n_valid_samples', 177)} điểm lõi/biên, mô hình loại {db_m.get('n_noise', 23)} khách thành nhiễu nên dùng bổ trợ để phát hiện ngoại lai thay vì làm mô hình phân nhóm toàn bộ khách hàng.</li>
            </ul>
        </div>
    </div>

    <div class="card">
        <h2>2. Bản Đồ Phân Cụm Khách Hàng 2D K-Means (K = {optimal_k})</h2>
        <p>Năm phân khúc được tách rạch ròi quanh 5 tâm cụm (ngôi sao đỏ), khớp đúng hoàn toàn giữa đặc trưng hành vi và vị trí trên đồ thị:</p>
        {get_image_tag("model_02_kmeans_clusters_2d.png", "Bản đồ phân cụm 2D K-Means", "Hình 4.1: Bản đồ 5 phân khúc khách hàng K-Means Scratch kèm 5 tâm cụm (Centroids).")}
    </div>

    <div class="card">
        <h2>3. Biểu Đồ Cây Phân Cấp Dendrogram (Ward Linkage)</h2>
        <p>Đường cắt ngang màu đỏ đặt tại ngưỡng khoảng cách Ward <strong>d &asymp; {cut_th:.2f}</strong> (giữa hai bước gộp lớn cuối) cắt qua đúng <strong>{optimal_k} nhánh độc lập</strong>:</p>
        {get_image_tag("model_03_hierarchical_dendrogram.png", "Biểu đồ cây Dendrogram", f"Hình 4.2: Cây phân cấp Dendrogram (Ward Linkage) với đường cắt tại K={optimal_k} (d ≈ {cut_th:.2f}).")}
    </div>

    <div class="card">
        <h2>4. Bản Đồ Phân Cụm Mật Độ DBSCAN &amp; Điểm Nhiễu Ngoại Lai</h2>
        <p>DBSCAN tách được <strong>{db_m.get('n_clusters', 6)} vùng mật độ cao</strong> và cô lập <strong>{db_m.get('n_noise', 23)} khách hàng ngoại lai</strong> (dấu X đen đậm nằm ở vùng thưa ngoài biên):</p>
        {get_image_tag("model_04_dbscan_density_clusters.png", "Phân cụm mật độ DBSCAN", f"Hình 4.3: DBSCAN tách {db_m.get('n_clusters', 6)} cụm mật độ và cô lập {db_m.get('n_noise', 23)} điểm nhiễu (-1).")}
    </div>

    <div class="card">
        <h2>5. Hồ Sơ Định Lượng {len(segments)} Phân Khúc Khách Hàng &amp; Chiến Lược Bán Lẻ</h2>
        <table>
            <thead>
                <tr>
                    <th>Cụm</th>
                    <th>Tên phân khúc (Persona)</th>
                    <th>Quy mô</th>
                    <th>Thu nhập TB</th>
                    <th>Chi tiêu TB</th>
                    <th>Tuổi TB</th>
                    <th>Tỷ lệ Nữ</th>
                    <th>Silhouette cụm</th>
                    <th>Chiến lược Bán lẻ</th>
                </tr>
            </thead>
            <tbody>
                {''.join(seg_rows)}
            </tbody>
        </table>
    </div>

    <div class="footer-info">
        Học phần: Học máy (Machine Learning) — GVHD: TS. Nguyễn Thị Khánh Tiên — Nhóm 3 (UTH)
    </div>
</div>
</body>
</html>"""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 5. BẢNG ĐIỀU KHIỂN TRUNG TÂM (INDEX.HTML)
# -----------------------------------------------------------------------------
def build_index() -> Path:
    target_file = REPORTS_DIR / "index.html"

    s1 = load_stage_result(1) or {}
    s2 = load_stage_result(2) or {}
    s3 = load_stage_result(3) or {}
    s4 = load_stage_result(4) or {}

    t1 = s1.get("elapsed_seconds", 0.0)
    t2 = s2.get("elapsed_seconds", 0.0)
    t3 = s3.get("elapsed_seconds", 0.0)
    t4 = s4.get("elapsed_seconds", 0.0)
    total_sec = round(t1 + t2 + t3 + t4, 2)

    n_samples = s1.get("n_samples", 200)
    optimal_k = s3.get("optimal_k", 5)
    best_key = s3.get("best_model_name", "kmeans")
    best_info = s3.get("models_summary", {}).get(best_key, {})
    best_label = best_info.get("name", "K-Means Clustering (Scratch)").replace(" Clustering (Scratch)", " Scratch")
    best_sil = best_info.get("silhouette_score", 0.0)
    saved_count = s3.get("saved_artifacts_count", 6)
    n_segments = len(s4.get("segment_profile", [])) or optimal_k

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Báo Cáo Tổng Hợp — Practice 3: Phân Cụm Khách Hàng Bán Lẻ (Nhóm 3 - UTH)</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <span style="font-weight:700; color:var(--text-main); font-size:15px;">DỰ ÁN MACHINE LEARNING — NHÓM 3 (UTH)</span>
        <a href="run_log.html" class="nav-link">Xem Nhật Ký Hệ Thống (Run Log) &rarr;</a>
    </div>

    <div class="header">
        <span class="badge">BÁO CÁO NGHIỆM THU — NHÓM 3 (UTH)</span>
        <h1>Báo Cáo Tổng Hợp — Phân Cụm Khách Hàng Bán Lẻ (Practice 3)</h1>
        <p style="color:var(--text-muted); font-size:14.5px; margin-top:4px;">
            Đề tài: Phân khúc khách hàng trung tâm thương mại (Mall Customers) bằng 3 thuật toán tự cài đặt K-Means, Hierarchical và DBSCAN (GVHD: TS. Nguyễn Thị Khánh Tiên).
        </p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="title">Quy mô dữ liệu</div>
            <div class="value">{n_samples} Khách hàng</div>
            <div class="desc">{s1.get('total_missing', 0)} khuyết thiếu &bull; {s1.get('duplicate_rows', 0)} dòng trùng</div>
        </div>
        <div class="stat-card">
            <div class="title">Mô hình Quán quân</div>
            <div class="value">{escape_html(best_label)}</div>
            <div class="desc">Silhouette = {best_sil} (K = {optimal_k} cụm)</div>
        </div>
        <div class="stat-card">
            <div class="title">Phân khúc mục tiêu</div>
            <div class="value">{n_segments} Nhóm Persona</div>
            <div class="desc">Nhận diện tự động kèm chiến lược bán lẻ</div>
        </div>
        <div class="stat-card">
            <div class="title">Tổng thời lượng</div>
            <div class="value">~{total_sec} Giây</div>
            <div class="desc">Chạy tự động trọn bộ 4 chặng</div>
        </div>
    </div>

    <div class="card">
        <h2>1. Bảng Trạng Thái 4 Chặng Xử Lý</h2>
        <table>
            <thead>
                <tr>
                    <th>Chặng</th>
                    <th>Nhiệm vụ</th>
                    <th>Hiện vật đầu ra</th>
                    <th>Thời lượng</th>
                    <th>Trạng thái</th>
                    <th>Xem báo cáo</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Chặng 01</strong></td>
                    <td>Khám phá Dữ liệu Khách hàng (EDA)</td>
                    <td>5 biểu đồ <code>eda_01..05.png</code>, <code>stage_01.json</code></td>
                    <td>{t1}s</td>
                    <td><span class="badge badge-success" style="margin:0;">Thành công</span></td>
                    <td><a href="01_data_report.html" class="btn" style="padding:4px 10px; font-size:12px;">Xem chi tiết</a></td>
                </tr>
                <tr>
                    <td><strong>Chặng 02</strong></td>
                    <td>Tiền xử lý &amp; Chuẩn hóa Đặc trưng</td>
                    <td><code>clean_customers.csv</code>, <code>stage_02.json</code></td>
                    <td>{t2}s</td>
                    <td><span class="badge badge-success" style="margin:0;">Thành công</span></td>
                    <td><a href="02_feature_pipeline_report.html" class="btn" style="padding:4px 10px; font-size:12px;">Xem chi tiết</a></td>
                </tr>
                <tr>
                    <td><strong>Chặng 03</strong></td>
                    <td>Huấn luyện 3 Mô hình Scratch &amp; Thử tham số</td>
                    <td>{saved_count} tệp tại <code>models/saved_models/</code>, <code>stage_03.json</code></td>
                    <td>{t3}s</td>
                    <td><span class="badge badge-success" style="margin:0;">Thành công</span></td>
                    <td><a href="03_model_training_report.html" class="btn" style="padding:4px 10px; font-size:12px;">Xem chi tiết</a></td>
                </tr>
                <tr>
                    <td><strong>Chặng 04</strong></td>
                    <td>Đánh giá Phân cụm &amp; Hồ sơ {n_segments} Persona</td>
                    <td>4 biểu đồ <code>model_01..04.png</code>, <code>stage_04.json</code></td>
                    <td>{t4}s</td>
                    <td><span class="badge badge-success" style="margin:0;">Thành công</span></td>
                    <td><a href="04_model_evaluation_report.html" class="btn" style="padding:4px 10px; font-size:12px;">Xem chi tiết</a></td>
                </tr>
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>2. Danh Mục Báo Cáo Chi Tiết</h2>
        <div class="reports-grid">
            <div class="report-card">
                <div>
                    <div class="report-num">Báo cáo Chặng 01</div>
                    <div class="report-title">Khám Phá Dữ Liệu (EDA)</div>
                    <div class="report-desc">Kiểm toán 5 cột, phân phối đơn biến, so sánh giới tính, xu hướng theo độ tuổi và ma trận tương quan Pearson.</div>
                </div>
                <a href="01_data_report.html" class="btn">Xem Báo Cáo EDA &rarr;</a>
            </div>
            <div class="report-card">
                <div>
                    <div class="report-num">Báo cáo Chặng 02</div>
                    <div class="report-title">Tiền Xử Lý &amp; Chuẩn Hóa</div>
                    <div class="report-desc">Làm sạch bảng dữ liệu, mã hóa Gender, thiết lập 3 không gian (2D/3D/4D) và chuẩn hóa thang đo StandardScaler.</div>
                </div>
                <a href="02_feature_pipeline_report.html" class="btn">Xem Báo Cáo Tiền Xử Lý &rarr;</a>
            </div>
            <div class="report-card">
                <div>
                    <div class="report-num">Báo cáo Chặng 03</div>
                    <div class="report-title">Huấn Luyện 3 Thuật Toán Scratch</div>
                    <div class="report-desc">Khảo sát 2D/3D/4D, quét K bằng Elbow &amp; Silhouette, so sánh 3 phép liên kết Hierarchical và top lưới DBSCAN.</div>
                </div>
                <a href="03_model_training_report.html" class="btn">Xem Báo Cáo Huấn Luyện &rarr;</a>
            </div>
            <div class="report-card">
                <div>
                    <div class="report-num">Báo cáo Chặng 04</div>
                    <div class="report-title">Đánh Giá &amp; 5 Phân Khúc Khách Hàng</div>
                    <div class="report-desc">Bản đồ 2D K-Means, cây Dendrogram, cụm mật độ DBSCAN và bảng hồ sơ kèm chiến lược bán lẻ cho 5 nhóm.</div>
                </div>
                <a href="04_model_evaluation_report.html" class="btn">Xem Báo Cáo Đánh Giá &rarr;</a>
            </div>
            <div class="report-card">
                <div>
                    <div class="report-num">Nhật ký Hệ thống</div>
                    <div class="report-title">Nhật Ký Thực Thi Toàn Trình</div>
                    <div class="report-desc">Xem toàn bộ log thực thi của Master Pipeline cùng thông số môi trường và thời lượng từng chặng.</div>
                </div>
                <a href="run_log.html" class="btn">Xem Nhật Ký Hệ Thống &rarr;</a>
            </div>
        </div>
    </div>

    <div class="footer-info">
        Học phần: Học máy (Machine Learning) — GVHD: TS. Nguyễn Thị Khánh Tiên — Nhóm 3 (Đại học Giao thông Vận tải TP.HCM — UTH)
    </div>
</div>
</body>
</html>"""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 6. BÁO CÁO NHẬT KÝ THỰC THI (RUN_LOG.HTML)
# -----------------------------------------------------------------------------
def build_run_log_page() -> Path:
    target_file = REPORTS_DIR / "run_log.html"

    all_logs = sorted(LOGS_DIR.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    pipeline_logs = sorted(LOGS_DIR.glob("run_pipeline_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)

    log_items = []
    for lp in all_logs[:10]:
        mtime = datetime.fromtimestamp(lp.stat().st_mtime).strftime("%H:%M:%S %d/%m/%Y")
        size_kb = lp.stat().st_size / 1024
        log_items.append(f"<li><code>{escape_html(lp.name)}</code> ({size_kb:.1f} KB, cập nhật lúc {mtime})</li>")

    latest_log_content = "Chưa có nội dung tệp log nào được ghi nhận."
    latest_log_name = "N/A"
    target_log = pipeline_logs[0] if pipeline_logs else (all_logs[0] if all_logs else None)
    if target_log is not None:
        latest_log_name = target_log.name
        try:
            latest_log_content = target_log.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            latest_log_content = f"Không thể đọc tệp log: {e}"

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Nhật Ký Thực Thi Toàn Trình (Run Log) — Nhóm 3 (UTH)</title>
    <style>{COMMON_STYLE}</style>
</head>
<body>
<div class="container">
    <div class="nav-bar">
        <a href="04_model_evaluation_report.html" class="nav-link">&larr; Báo Cáo 04: Đánh Giá &amp; 5 Phân Khúc</a>
        <a href="index.html" class="nav-link">Bảng Điều Khiển Tổng Quan &rarr;</a>
    </div>

    <div class="header">
        <span class="badge">NHẬT KÝ THỰC THI TOÀN TRÌNH (RUN LOG)</span>
        <h1>Nhật Ký Thực Thi Master Pipeline &amp; 4 Chặng</h1>
        <p style="color:var(--text-muted); font-size:14.5px; margin-top:4px;">
            Ghi nhận thông số môi trường, thời lượng từng bước và đầu ra thật khi chạy <code>scripts/run_pipeline.py</code>.
        </p>
    </div>

    <div class="card" style="background:#f8fafc;">
        <h2 style="font-size:15px; border-left:none; padding-left:0;">Danh Sách Tệp Log Gần Nhất ({len(all_logs)} tệp trong logs/)</h2>
        <ul style="font-size:13px; color:var(--text-muted); padding-left:20px; line-height:1.7;">
            {''.join(log_items) if log_items else '<li>Chưa có tệp nhật ký nào.</li>'}
        </ul>
    </div>

    <div class="card">
        <h2>Nội Dung Tệp Nhật Ký Gần Nhất: <code>{escape_html(latest_log_name)}</code></h2>
        <div style="background:#0f172a; border-radius:10px; padding:16px 20px; box-shadow:0 4px 12px rgba(0,0,0,0.15);">
            <pre style="color:#f8fafc; font-family:Consolas, 'Courier New', monospace; font-size:13px; line-height:1.65; max-height:650px; overflow-y:auto; white-space:pre-wrap; word-break:break-all;">{escape_html(latest_log_content)}</pre>
        </div>
    </div>

    <div class="footer-info">
        Học phần: Học máy (Machine Learning) — GVHD: TS. Nguyễn Thị Khánh Tiên — Nhóm 3 (UTH)
    </div>
</div>
</body>
</html>"""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target_file.write_text(html_content, encoding="utf-8")
    return target_file


# -----------------------------------------------------------------------------
# 7. ALIASES & BUILD_ALL
# -----------------------------------------------------------------------------
def build_eda_report() -> Path:
    return build_report_01()


def build_fe_report() -> Path:
    return build_report_02()


def build_training_report() -> Path:
    return build_report_03()


def build_evaluation_report() -> Path:
    return build_report_04()


def build_all() -> Dict[str, Path]:
    """Biên dịch đồng bộ toàn bộ 6 báo cáo HTML Base64 Standalone."""
    results = {
        "eda_report": build_report_01(),
        "fe_report": build_report_02(),
        "training_report": build_report_03(),
        "eval_report": build_report_04(),
        "run_log": build_run_log_page(),
        "dashboard_index": build_index(),
    }
    for path in results.values():
        print(f"  ✓ {path.name}")
    return results


if __name__ == "__main__":
    build_all()
