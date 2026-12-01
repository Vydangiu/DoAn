from pathlib import Path
import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from db import configured, save_prediction, save_scenario, history, scenarios, delete_prediction, delete_scenario

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'Sample - Superstore.csv'
MODEL = ROOT / 'models' / 'best_model.pkl'
OUTPUTS = ROOT / 'outputs'

st.set_page_config(
    page_title='Superstore | Phân tích doanh nghiệp bán lẻ ',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── Base ─────────────────────────────────────────── */
html, body, [class*="css"], button, input, textarea, select {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.stApp {
    background: #f8f9fb;
    color: #0f172a;
}
.block-container {
    padding-top: 1.75rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1280px;
}

/* ── Typography (tăng kích thước tiêu đề) ─────────── */
h1, h2, h3, h4 {
    color: #0f172a !important;
    letter-spacing: -0.02em;
    font-weight: 600 !important;
}
h1 { font-size: 1.75rem !important; line-height: 1.3 !important; }
h2 { font-size: 1.4rem !important; }
h3 { font-size: 1.2rem !important; }
.stMarkdown p { color: #475569; font-size: 0.95rem; line-height: 1.6; }

/* ── Dark sidebar ─────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #0f172a !important;
    border-right: none !important;
}
section[data-testid="stSidebar"] > div:first-child {
    background: #0f172a;
    padding-top: 1.5rem;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
    color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #94a3b8 !important;
}
section[data-testid="stSidebar"] hr {
    border-color: #1e293b !important;
    margin: 0.85rem 0;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.35rem;
}
section[data-testid="stSidebar"] .stRadio > div {
    gap: 0.2rem !important;
}
section[data-testid="stSidebar"] .stRadio label {
    color: #cbd5e1 !important;
    font-size: 0.92rem !important;
    font-weight: 450 !important;
    padding: 0.5rem 0.7rem !important;
    border-radius: 6px;
    transition: background 0.12s;
}
section[data-testid="stSidebar"] .stRadio label:hover {
    background: #1e293b;
    color: #f1f5f9 !important;
}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    display: none;
}

/* ── KPI metrics ──────────────────────────────────── */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.1rem 1.2rem 1rem;
    box-shadow: none;
    min-height: 98px;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    color: #64748b !important;
    letter-spacing: 0.02em;
}
div[data-testid="stMetricValue"] {
    font-size: 1.55rem !important;
    font-weight: 600 !important;
    color: #0f172a !important;
    letter-spacing: -0.025em;
    line-height: 1.25 !important;
}
div[data-testid="stMetricDelta"] {
    font-size: 0.85rem;
}

/* ── Bordered containers ──────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    padding: 1.25rem 1.35rem !important;
    box-shadow: none !important;
}

/* ── Charts ───────────────────────────────────────── */
[data-testid="stPlotlyChart"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.75rem 0.5rem 0.4rem;   
}

/* ── Data tables ──────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    overflow: hidden;
}

/* ── Buttons ──────────────────────────────────────── */
.stButton > button {
    border-radius: 7px !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    min-height: 2.55rem;
    border: 1px solid #cbd5e1 !important;
    background: #ffffff !important;
    color: #334155 !important;
    transition: all 0.12s ease;
}
.stButton > button:hover {
    border-color: #94a3b8 !important;
    background: #f8fafc !important;
}
.stButton > button[kind="primary"] {
    background: #2563eb !important;
    border: 1px solid #2563eb !important;
    color: #ffffff !important;
}
.stButton > button[kind="primary"]:hover {
    background: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
}

/* ── Form labels & inputs ─────────────────────────── */
[data-testid="stWidgetLabel"] {
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: #475569 !important;
    margin-bottom: 0.25rem !important;
}
.stSelectbox > div > div,
.stNumberInput > div > div,
.stDateInput > div > div,
.stTextInput > div > div {
    border-radius: 7px !important;
}

/* ── Tabs ─────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    border-bottom: 1px solid #e2e8f0;
}
.stTabs [data-baseweb="tab"] {
    font-weight: 500;
    font-size: 0.92rem;
    color: #64748b;
    padding: 0.65rem 1.1rem;
}
.stTabs [aria-selected="true"] {
    color: #0f172a !important;
}

/* ── Page header ──────────────────────────────────── */
.hero {
    padding: 0 0 1.4rem 0;
    background: transparent;
    border-radius: 0;
    border: none;
    border-bottom: 1px solid #e2e8f0;
    margin-bottom: 1.75rem;
}
.hero h2 {
    color: #0f172a !important;
    margin: 0 0 0.4rem 0 !important;
    font-size: 1.6rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.025em;
}
.hero p {
    color: #64748b !important;
    margin: 0 !important;
    font-size: 0.98rem;
    line-height: 1.55;
}

/* ── Spacing ──────────────────────────────────────── */
.block-container > div[data-testid="stVerticalBlock"] {
    gap: 1.3rem;
}
[data-testid="stVerticalBlock"] {
    gap: 0.85rem;
}
[data-testid="stHorizontalBlock"] {
    gap: 1.1rem;
}

/* ── Alerts ───────────────────────────────────────── */
div[data-testid="stAlert"] {
    border-radius: 8px;
    border-width: 1px;
}

/* ── Caption ──────────────────────────────────────── */
.stCaption, [data-testid="stCaptionContainer"] {
    color: #94a3b8 !important;
    font-size: 0.85rem !important;
}

/* ── Expander ─────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background: #ffffff;
}

/* ── Multiselect chips ────────────────────────────── */
[data-baseweb="tag"] {
    border-radius: 5px !important;
}

/* ── Responsive ───────────────────────────────────── */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1.2rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .hero { padding-bottom: 1.1rem; margin-bottom: 1.2rem; }
    .hero h2 { font-size: 1.4rem !important; }
    [data-testid="stHorizontalBlock"] { gap: 0.6rem; }
    div[data-testid="stMetric"] {
        min-height: 88px;
        padding: 0.9rem 1rem;
    }
    div[data-testid="stMetricValue"] { font-size: 1.35rem !important; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_data():
    try:
        df = pd.read_csv(DATA, encoding='utf-8-sig')
    except UnicodeDecodeError:
        df = pd.read_csv(DATA, encoding='latin-1')
    df.columns = [c.strip() for c in df.columns]
    for c in ['Order Date', 'Ship Date']:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors='coerce', format='%m/%d/%Y')
    if 'Unit Price' not in df:
        den = df['Quantity'] * (1 - df['Discount'])
        df['Unit Price'] = df['Sales'] / den.replace(0, np.nan)
    if 'Shipping Days' not in df:
        df['Shipping Days'] = (df['Ship Date'] - df['Order Date']).dt.days
    df['Profit Margin'] = df['Profit'] / df['Sales'].replace(0, np.nan)
    required = {'Sales', 'Profit', 'Discount', 'Quantity', 'Category', 'Sub-Category', 'Region', 'Segment', 'State', 'Ship Mode', 'Order Date', 'Ship Date', 'Order ID', 'Row ID'}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError('CSV thiếu cột: ' + ', '.join(missing))
    return df


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL)


def money(v):
    return f'${v:,.2f}'


def choices(df, col):
    return sorted(df[col].dropna().astype(str).unique().tolist())


# def chart(fig):
#     fig.update_layout(
#         template='plotly_white',
#         font=dict(family='Inter, sans-serif', size=12, color='#475569'),
#         margin=dict(l=12, r=12, t=44, b=12),
#         paper_bgcolor='rgba(0,0,0,0)',
#         plot_bgcolor='rgba(0,0,0,0)',
#         legend_title_text='',
#         legend=dict(font=dict(size=11), bgcolor='rgba(0,0,0,0)'),
#         title_font=dict(size=14, color='#0f172a', family='Inter, sans-serif'),
#         xaxis=dict(
#             gridcolor='#f1f5f9',
#             zeroline=False,
#             linecolor='#e2e8f0',
#             tickfont=dict(size=11, color='#64748b'),
#         ),
#         yaxis=dict(
#             gridcolor='#f1f5f9',
#             zeroline=False,
#             linecolor='#e2e8f0',
#             tickfont=dict(size=11, color='#64748b'),
#         ),
#         colorway=['#3b82f6', '#14b8a6', '#8b5cf6', '#f59e0b', '#ef4444', '#64748b'],
#     )
#     st.plotly_chart(fig, use_container_width=True)
# def chart(fig):
#     fig.update_layout(
#         template='plotly_white',
#         font=dict(family='Inter, sans-serif', size=13, color='#475569'),
#         margin=dict(l=40, r=30, t=50, b=40),          # giảm margin 2 bên
#         paper_bgcolor='rgba(0,0,0,0)',
#         plot_bgcolor='rgba(0,0,0,0)',
#         legend_title_text='',
#         legend=dict(
#             orientation='h',                            # legend nằm ngang
#             yanchor='bottom',
#             y=1.02,
#             xanchor='right',
#             x=1,
#             font=dict(size=13),
#             bgcolor='rgba(0,0,0,0)'
#         ),
#         title_font=dict(size=15, color='#0f172a', family='Inter, sans-serif'),
#         xaxis=dict(
#             gridcolor='#f1f5f9',
#             zeroline=False,
#             linecolor='#e2e8f0',
#             tickfont=dict(size=12, color='#64748b'),
#             title_font=dict(size=13)
#         ),
#         yaxis=dict(
#             gridcolor='#f1f5f9',
#             zeroline=False,
#             linecolor='#e2e8f0',
#             tickfont=dict(size=12, color='#64748b'),
#             title_font=dict(size=13)
#         ),
#         colorway=['#3b82f6', '#14b8a6', '#8b5cf6', '#f59e0b', '#ef4444', '#64748b'],
#         height=420,                                     # tăng chiều cao biểu đồ
#     )
#     st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
def chart(fig):
    fig.update_layout(
        template='plotly_white',
        font=dict(family='Inter, sans-serif', size=13, color='#475569'),

        # Tăng khoảng trống cho tiêu đề và legend
        margin=dict(l=40, r=30, t=70, b=80),

        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',

        legend_title_text='',
        legend=dict(
            orientation='h',
            yanchor='top',
            y=-0.18,
            xanchor='center',
            x=0.5,
            font=dict(size=12),
            bgcolor='rgba(0,0,0,0)'
        ),

        title_font=dict(
            size=15,
            color='#0f172a',
            family='Inter, sans-serif'
        ),

        xaxis=dict(
            gridcolor='#f1f5f9',
            zeroline=False,
            linecolor='#e2e8f0',
            tickfont=dict(size=12, color='#64748b'),
            title_font=dict(size=13)
        ),

        yaxis=dict(
            gridcolor='#f1f5f9',
            zeroline=False,
            linecolor='#e2e8f0',
            tickfont=dict(size=12, color='#64748b'),
            title_font=dict(size=13)
        ),

        colorway=[
            '#3b82f6',
            '#14b8a6',
            '#8b5cf6',
            '#f59e0b',
            '#ef4444',
            '#64748b'
        ],

        height=440
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={'displayModeBar': False}
    )
def hero(title, description):
    st.markdown(
        f'<div class="hero"><h2>{title}</h2><p>{description}</p></div>',
        unsafe_allow_html=True
    )


def make_features(inp):
    date = pd.Timestamp(inp['order_date'])
    return pd.DataFrame([{
        'Sales': inp['unit_price'] * inp['quantity'] * (1 - inp['discount']),
        'Quantity': inp['quantity'],
        'Discount': inp['discount'],
        'Unit Price': inp['unit_price'],
        'Shipping Days': inp['shipping_days'],
        'Order Year': date.year,
        'Order Month': date.month,
        'Order Weekday': date.dayofweek,
        'Ship Mode': inp['ship_mode'],
        'Segment': inp['segment'],
        'Category': inp['category'],
        'Sub-Category': inp['sub_category'],
        'Region': inp['region'],
        'State': inp['state']
    }])


def predict(inp, model):
    features = make_features(inp)
    margin = float(np.asarray(model.predict(features)).reshape(-1)[0])
    sales = float(features['Sales'].iloc[0])
    profit = sales * margin
    return {'sales': sales, 'margin': margin, 'profit': profit}


def input_form(df, prefix='p', sample=True):
    seed = None
    if sample:
        mode = st.radio(
            'Cách nhập thông tin',
            ['Tạo giao dịch mới', 'Điền từ giao dịch mẫu'],
            horizontal=True,
            key=f'{prefix}_mode'
        )
        if mode == 'Điền từ giao dịch mẫu':
            idx = st.number_input(
                'Dòng dữ liệu mẫu (mã dòng)',
                min_value=int(df['Row ID'].min()),
                max_value=int(df['Row ID'].max()),
                value=int(df['Row ID'].iloc[0]),
                step=1,
                key=f'{prefix}_row'
            )
            matching = df[df['Row ID'] == idx]
            if not matching.empty:
                seed = matching.iloc[0]
            else:
                st.warning('Không tìm thấy dòng này. Bạn có thể chọn một mã dòng khác.')

    def val(col, default):
        return seed[col] if seed is not None and col in seed and pd.notna(seed[col]) else default

    st.markdown('**Thông tin sản phẩm và khách hàng**')
    a, b, c = st.columns(3)
    categories = choices(df, 'Category')
    category = a.selectbox(
        'Danh mục sản phẩm',
        categories,
        index=categories.index(val('Category', categories[0])) if val('Category', categories[0]) in categories else 0,
        key=f'{prefix}_cat'
    )
    subcategories = choices(df[df['Category'] == category], 'Sub-Category')
    sub_default = val('Sub-Category', subcategories[0])
    subcat = b.selectbox(
        'Nhóm sản phẩm',
        subcategories,
        index=subcategories.index(sub_default) if sub_default in subcategories else 0,
        key=f'{prefix}_sub'
    )
    segments = choices(df, 'Segment')
    seg_default = val('Segment', segments[0])
    segment = c.selectbox(
        'Nhóm khách hàng',
        segments,
        index=segments.index(seg_default) if seg_default in segments else 0,
        key=f'{prefix}_seg'
    )

    st.markdown('**Khu vực và phương thức giao hàng**')
    a, b, c = st.columns(3)
    regions = choices(df, 'Region')
    region_default = val('Region', regions[0])
    region = a.selectbox(
        'Khu vực',
        regions,
        index=regions.index(region_default) if region_default in regions else 0,
        key=f'{prefix}_reg'
    )
    states = choices(df[df['Region'] == region], 'State')
    state_default = val('State', states[0])
    state = b.selectbox(
        'Bang / Tiểu bang',
        states,
        index=states.index(state_default) if state_default in states else 0,
        key=f'{prefix}_state'
    )
    modes = choices(df, 'Ship Mode')
    mode_default = val('Ship Mode', modes[0])
    ship = c.selectbox(
        'Phương thức vận chuyển',
        modes,
        index=modes.index(mode_default) if mode_default in modes else 0,
        key=f'{prefix}_ship'
    )

    st.markdown('**Giá bán và thời gian**')
    a, b, c = st.columns(3)
    qty = int(a.number_input(
        'Số lượng',
        min_value=1,
        max_value=10000,
        value=int(val('Quantity', 2)),
        step=1,
        key=f'{prefix}_qty'
    ))
    unit = float(b.number_input(
        'Đơn giá trước giảm ($)',
        min_value=0.01,
        max_value=1000000.0,
        value=float(round(val('Unit Price', 100.0), 2)),
        step=1.0,
        key=f'{prefix}_unit',
        help='Đơn giá gốc, trước khi áp dụng mức giảm giá'
    ))
    disc = float(c.number_input(
        'Giảm giá (%)',
        min_value=0,
        max_value=95,
        value=int(round(float(val('Discount', 0.1)) * 100)),
        step=5,
        key=f'{prefix}_disc'
    )) / 100

    a, b = st.columns(2)
    default_date = val('Order Date', pd.Timestamp('2017-11-01'))
    order_date = a.date_input(
        'Ngày đặt hàng',
        value=pd.Timestamp(default_date).date(),
        key=f'{prefix}_date'
    )
    shipping = int(b.number_input(
        'Số ngày vận chuyển',
        min_value=0,
        max_value=90,
        value=max(0, int(val('Shipping Days', 4))),
        key=f'{prefix}_days'
    ))

    st.caption('Các trường phân loại lấy từ bộ dữ liệu mẫu để khớp với mô hình đã huấn luyện. Giá trị số có thể nhập mới; dự đoán ngoài phạm vi dữ liệu huấn luyện có thể kém tin cậy.')
    return dict(
        category=category,
        sub_category=subcat,
        segment=segment,
        region=region,
        state=state,
        ship_mode=ship,
        quantity=qty,
        unit_price=unit,
        discount=disc,
        order_date=str(order_date),
        shipping_days=shipping
    )


# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown('### Superstore ')
    st.caption('Phân tích doanh nghiệp bán lẻ')
    st.divider()
    page = st.radio(
        'Điều hướng',
        [
            'Tổng quan kinh doanh',
            'Phân tích doanh thu & lợi nhuận',
            'Dự đoán lợi nhuận',
            'Mô phỏng kịch bản giảm giá',
            'Lịch sử dự đoán',
        ],
        label_visibility='collapsed',
    )
    st.divider()


# ── Load data ──────────────────────────────────────────────
if not DATA.exists():
    st.error('Chưa tìm thấy tệp dữ liệu Sample - Superstore.csv. Hãy đặt file đúng vị trí theo hướng dẫn README.')
    st.stop()

try:
    df = load_data()
except Exception as exc:
    st.error(f'Không đọc được tệp CSV: {exc}')
    st.stop()


# ── Pages ──────────────────────────────────────────────────
if page == 'Tổng quan kinh doanh':
    hero(
        'Tổng quan kinh doanh',
        'Theo dõi doanh thu, lợi nhuận và các chỉ số hiệu quả kinh doanh từ dữ liệu bán lẻ.'
    )

    a, b, c = st.columns(3)
    with a:
        cats = st.multiselect('Danh mục', choices(df, 'Category'), default=choices(df, 'Category'))
    with b:
        regs = st.multiselect('Khu vực', choices(df, 'Region'), default=choices(df, 'Region'))
    with c:
        segs = st.multiselect('Nhóm khách hàng', choices(df, 'Segment'), default=choices(df, 'Segment'))

    d = df[df['Category'].isin(cats) & df['Region'].isin(regs) & df['Segment'].isin(segs)].copy()
    if d.empty:
        st.info('Không có dữ liệu cho bộ lọc này.')
        st.stop()

    total_sales = d['Sales'].sum()
    total_profit = d['Profit'].sum()
    a, b, c, e = st.columns(4)
    a.metric('Tổng doanh thu', money(total_sales))
    b.metric('Tổng lợi nhuận', money(total_profit))
    c.metric('Tỷ suất lợi nhuận', f'{total_profit / total_sales:.1%}' if total_sales else '—')
    e.metric('Số đơn hàng', f"{d['Order ID'].nunique():,}")

    st.markdown('### Xu hướng kinh doanh')
    d['Tháng'] = d['Order Date'].dt.to_period('M').dt.to_timestamp()
    monthly = d.groupby('Tháng', as_index=False)[['Sales', 'Profit']].sum().rename(
        columns={'Sales': 'Doanh thu', 'Profit': 'Lợi nhuận'}
    )
    chart(px.line(
        monthly, x='Tháng', y=['Doanh thu', 'Lợi nhuận'],
        markers=True,
        labels={'value': 'Giá trị ($)', 'variable': 'Chỉ tiêu'}
    ))

    a, b = st.columns(2)
    with a:
        bycat = d.groupby('Category', as_index=False)[['Sales', 'Profit']].sum().rename(
            columns={'Category': 'Danh mục', 'Sales': 'Doanh thu', 'Profit': 'Lợi nhuận'}
        )
        chart(px.bar(bycat, x='Danh mục', y=['Doanh thu', 'Lợi nhuận'], barmode='group', title='Theo danh mục'))
    with b:
        byreg = d.groupby('Region', as_index=False)['Profit'].sum().rename(
            columns={'Region': 'Khu vực', 'Profit': 'Lợi nhuận'}
        )
        chart(px.bar(byreg, x='Khu vực', y='Lợi nhuận', title='Lợi nhuận theo khu vực', labels={'Lợi nhuận': 'Lợi nhuận ($)'}))




elif page == 'Phân tích doanh thu & lợi nhuận':
    hero(
        'Phân tích doanh thu & lợi nhuận',
        'Khám phá mối quan hệ giữa mức giảm giá, nhóm sản phẩm, khu vực và khả năng sinh lời.'
    )

    a, b = st.columns(2)
    with a:
        d = df.groupby('Sub-Category', as_index=False)[['Sales', 'Profit']].sum().sort_values('Profit').rename(
            columns={'Sub-Category': 'Nhóm sản phẩm', 'Profit': 'Lợi nhuận', 'Sales': 'Doanh thu'}
        )
        chart(px.bar(
            d, x='Lợi nhuận', y='Nhóm sản phẩm', orientation='h',
            title='Lợi nhuận theo nhóm sản phẩm',
            labels={'Lợi nhuận': 'Lợi nhuận ($)'}
        ))

    with b:
        sample = df.sample(min(2500, len(df)), random_state=42)
        chart(px.scatter(
            sample, x='Discount', y='Profit', color='Category', opacity=0.55,
            title='Mối quan hệ giữa giảm giá và lợi nhuận',
            labels={'Discount': 'Giảm giá', 'Profit': 'Lợi nhuận ($)', 'Category': 'Danh mục'}
        ))

    bins = [-0.001, 0, 0.1, 0.2, 0.3, 0.5, 1.0]
    labels = ['0%', '(0–10%]', '(10–20%]', '(20–30%]', '(30–50%]', '(50–100%]']
    d = df.copy()
    d['Nhóm giảm giá'] = pd.cut(d['Discount'], bins=bins, labels=labels)
    summary = d.groupby('Nhóm giảm giá', observed=True).agg(
        so_dong=('Profit', 'size'),
        loi_nhuan_tb=('Profit', 'mean'),
        ty_le_lo=('Profit', lambda x: (x < 0).mean())
    ).reset_index()

    a, b = st.columns([1.5, 1])
    with a:
        chart(px.bar(
            summary, x='Nhóm giảm giá', y='loi_nhuan_tb',
            title='Lợi nhuận trung bình theo mức giảm giá',
            labels={'loi_nhuan_tb': 'Lợi nhuận TB ($)'}
        ))
    with b:
        st.markdown('#### Bảng phân tích')
        st.dataframe(
            summary.rename(columns={
                'so_dong': 'Số dòng',
                'loi_nhuan_tb': 'Lợi nhuận TB',
                'ty_le_lo': 'Tỷ lệ lỗ'
            }),
            hide_index=True,
            use_container_width=True
        )

    st.info('Lưu ý: Đây là mối liên hệ quan sát được, không chứng minh giảm giá là nguyên nhân trực tiếp gây ra thay đổi lợi nhuận.')


elif page == 'Dự đoán lợi nhuận':
    hero(
        'Dự đoán lợi nhuận',
        'Nhập thông tin giao dịch mới hoặc chọn mẫu sẵn có để ước tính lợi nhuận bằng mô hình XGBoost.'
    )

    if not MODEL.exists():
        st.warning('Thiếu tệp mô hình best_model.pkl. Bạn cần xuất mô hình cuối cùng từ notebook.')
        st.stop()

    with st.container(border=True):
        inp = input_form(df, 'predict')

    calc = inp['unit_price'] * inp['quantity'] * (1 - inp['discount'])
    st.metric('Doanh thu tính toán từ đầu vào', money(calc))

    if st.button('Dự đoán ngay', type='primary', use_container_width=True):
        try:
            model = load_model()
            result = predict(inp, model)
            st.session_state['prediction'] = (inp, result)
        except Exception as exc:
            st.error(f'Không thể dự đoán: {exc}. Kiểm tra cấu trúc đặc trưng của tệp mô hình có khớp notebook không.')

    if 'prediction' in st.session_state:
        last, result = st.session_state['prediction']
        st.markdown('### Kết quả dự đoán')
        a, b, c = st.columns(3)
        a.metric('Doanh thu tính toán', money(result['sales']))
        b.metric('Lợi nhuận dự đoán', money(result['profit']))
        c.metric('Tỷ suất lợi nhuận dự đoán', f"{result['margin']:.2%}")
        st.caption('Mô hình dự đoán tỷ suất lợi nhuận; Lợi nhuận = Doanh thu tính toán × Tỷ suất dự đoán. Đây là ước lượng, không phải lợi nhuận chắc chắn.')

        if configured():
            if st.button('Lưu kết quả'):
                try:
                    st.success(f'Đã lưu bản ghi #{save_prediction(last, result)} vào cơ sở dữ liệu')
                except Exception as exc:
                    st.error(f'Không lưu được: {exc}')
        else:
            st.info('Muốn lưu lịch sử? Thiết lập biến môi trường DATABASE_URL kết nối tới PostgreSQL (schema retail).')


elif page == 'Mô phỏng kịch bản giảm giá':
    hero(
        'Mô phỏng kịch bản giảm giá',
        'Giữ nguyên đơn giá, số lượng và các yếu tố khác để so sánh lợi nhuận dự đoán ở nhiều mức giảm giá khác nhau.'
    )

    if not MODEL.exists():
        st.warning('Thiếu tệp mô hình best_model.pkl để mô phỏng.')
        st.stop()

    with st.expander('1. Thiết lập giao dịch để mô phỏng', expanded=True):
        inp = input_form(df, 'whatif')

    a, b = st.columns(2)
    with a:
        max_discount = st.slider('Mức giảm giá cao nhất (%)', 10, 80, 50, 5)
    with b:
        step = st.select_slider('Bước nhảy (%)', options=[5, 10, 20], value=10)

    if st.button('Chạy mô phỏng', type='primary', use_container_width=True):
        try:
            model = load_model()
            points = []
            for d in range(0, max_discount + 1, step):
                candidate = {**inp, 'discount': d / 100}
                points.append({'discount': d / 100, **predict(candidate, model)})
            st.session_state['simulation'] = (inp, points)
        except Exception as exc:
            st.error(f'Không chạy được mô phỏng: {exc}')

    if 'simulation' in st.session_state:
        base, points = st.session_state['simulation']
        results = pd.DataFrame(points)
        results['Mức giảm giá (%)'] = results['discount'] * 100
        chart(px.line(
            results, x='Mức giảm giá (%)', y='profit', markers=True,
            title='Lợi nhuận dự đoán theo mức giảm giá',
            labels={'profit': 'Lợi nhuận dự đoán ($)'}
        ))
        best = results.loc[results['profit'].idxmax()]
        st.success(f"Trong các mức đã thử, {best['discount']:.0%} có lợi nhuận dự đoán cao nhất: {money(best['profit'])}.")

        display = results.rename(columns={
            'discount': 'Giảm giá',
            'sales': 'Doanh thu tính toán',
            'margin': 'Tỷ suất dự đoán',
            'profit': 'Lợi nhuận dự đoán'
        })
        st.dataframe(
            display[['Mức giảm giá (%)', 'Doanh thu tính toán', 'Lợi nhuận dự đoán', 'Tỷ suất dự đoán']],
            hide_index=True,
            use_container_width=True
        )
        st.caption('Mô phỏng không tính phản ứng nhu cầu mua hàng khi thay đổi giá; không phải kết luận về mức giảm giá tối ưu thực tế.')

        if configured():
            name = st.text_input('Tên kịch bản để lưu', value='So sánh mức giảm giá')
            if st.button('Lưu kịch bản'):
                if not name.strip():
                    st.warning('Vui lòng đặt tên kịch bản.')
                else:
                    try:
                        st.success(f'Đã lưu kịch bản #{save_scenario(name.strip(), base, points)}')
                    except Exception as exc:
                        st.error(f'Không lưu được: {exc}')


elif page == 'Hiệu suất mô hình':
    hero(
        'Hiệu suất mô hình',
        'Xem kết quả so sánh mô hình, mức độ quan trọng của các đặc trưng (SHAP) và kết quả phân nhóm sản phẩm.'
    )

    st.markdown('### So sánh mô hình')
    comparison = None
    for p in [OUTPUTS / 'model_comparison.csv', OUTPUTS / 'model_comparison_test.csv']:
        if p.exists():
            comparison = pd.read_csv(p)
            break
    if comparison is None:
        st.info('Chưa có tệp so sánh mô hình. Hãy xuất bảng so sánh từ notebook để hiển thị số liệu thực tế.')
    else:
        st.dataframe(comparison, hide_index=True, use_container_width=True)

    st.markdown('### Giải thích SHAP')
    shap_file = OUTPUTS / 'shap_global.csv'
    if shap_file.exists():
        sh = pd.read_csv(shap_file)
        feature = next((c for c in sh if c.lower() in ['feature', 'feature_name', 'đặc trưng']), None)
        value = next((c for c in sh if c.lower() in ['mean_abs_shap', 'importance', 'shap_value']), None)
        if feature and value:
            chart(px.bar(
                sh.sort_values(value).tail(20),
                x=value, y=feature, orientation='h',
                title='Mức độ quan trọng toàn cục theo SHAP'
            ))
        else:
            st.dataframe(sh, use_container_width=True, hide_index=True)
    else:
        st.info('Chưa có tệp SHAP. Hãy xuất giá trị trung bình |SHAP| từ notebook để hiển thị biểu đồ.')

    st.markdown('### Phân nhóm sản phẩm (K-Means)')
    cluster_file = next((p for p in [OUTPUTS / 'cluster_result.csv', OUTPUTS / 'cluster_result_test.csv'] if p.exists()), None)
    if cluster_file:
        clusters = pd.read_csv(cluster_file)
        st.dataframe(clusters, hide_index=True, use_container_width=True)
    else:
        st.info('Chưa có tệp kết quả phân cụm. Hãy xuất kết quả từ notebook để hiển thị.')
    st.caption('K-Means dùng để mô tả nhóm sản phẩm, không dùng để dự đoán lợi nhuận.')


elif page == 'Lịch sử dự đoán':
    hero(
        'Lịch sử dự đoán',
        'Tra cứu các kết quả dự đoán và kịch bản mô phỏng đã lưu trong hệ thống.'
    )

    if not configured():
        st.info('Chưa cấu hình cơ sở dữ liệu. Thiết lập DATABASE_URL để sử dụng chức năng lưu trữ.')
        st.stop()

    try:
        a, b = st.tabs(['Lịch sử dự đoán', 'Kịch bản giảm giá'])
        with a:
            records = history()
            if records.empty:
                st.info('Chưa có kết quả dự đoán nào được lưu.')
            else:
                st.dataframe(records, hide_index=True, use_container_width=True)
                with st.expander('Xóa một dự đoán đã lưu'):
                    selected = st.selectbox(
                        'Mã dự đoán',
                        records['prediction_id'].astype(int).tolist(),
                        key='delete_prediction_id'
                    )
                    confirm = st.checkbox('Tôi xác nhận muốn xóa dự đoán này', key='confirm_delete_prediction')
                    if st.button('Xóa dự đoán', disabled=not confirm):
                        delete_prediction(int(selected))
                        st.success('Đã xóa dự đoán.')
                        st.rerun()
        with b:
            records = scenarios()
            if records.empty:
                st.info('Chưa có kịch bản nào được lưu.')
            else:
                st.dataframe(records, hide_index=True, use_container_width=True)
                with st.expander('Xóa một kịch bản đã lưu'):
                    selected = st.selectbox(
                        'Mã kịch bản',
                        records['scenario_id'].astype(int).tolist(),
                        key='delete_scenario_id'
                    )
                    confirm = st.checkbox(
                        'Tôi xác nhận muốn xóa kịch bản và các kết quả liên quan',
                        key='confirm_delete_scenario'
                    )
                    if st.button('Xóa kịch bản', disabled=not confirm):
                        delete_scenario(int(selected))
                        st.success('Đã xóa kịch bản.')
                        st.rerun()
    except Exception as exc:
        st.error(f'Không truy cập được cơ sở dữ liệu: {exc}. Kiểm tra DATABASE_URL và cấu trúc bảng trong schema retail.')