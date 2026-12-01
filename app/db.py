import json
import os
from contextlib import contextmanager


def configured():
    return bool(os.getenv("DATABASE_URL"))


@contextmanager
def connection():
    import psycopg

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("Chưa thiết lập biến môi trường DATABASE_URL.")

    # psycopg 3 nhận postgresql://, không nhận SQLAlchemy driver prefix.
    for prefix in ("postgresql+psycopg2://", "postgresql+psycopg://"):
        if database_url.startswith(prefix):
            database_url = "postgresql://" + database_url[len(prefix):]
            break

    with psycopg.connect(database_url, connect_timeout=5) as conn:
        yield conn


def save_prediction(payload, result):   
    with connection() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO retail.prediction_history
            (prediction_name, input_data, calculated_sales, predicted_margin,
             predicted_profit, model_version)
            VALUES (%s, %s::jsonb, %s, %s, %s, %s)
            RETURNING prediction_id""",
            ('Dự đoán Profit', json.dumps(payload, ensure_ascii=False, default=str),
             result['sales'], result['margin'], result['profit'],
             'XGBoost Profit Margin (best_model.pkl)'))
        return cur.fetchone()[0]


def save_scenario(name, payload, points):
    """Lưu kịch bản; cần schema cho phép scenarios.user_id và
    scenario_results.model_id là NULL.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO retail.scenarios
            (name, description, scope_type, input_params, objective)
            VALUES (%s, %s, %s, %s::jsonb, %s) RETURNING scenario_id""",
            (name, 'Mô phỏng Discount bằng best_model.pkl', 'portfolio',
             json.dumps(payload, ensure_ascii=False, default=str), 'max_profit'))
        sid = cur.fetchone()[0]
        for i, point in enumerate(points, 1):
            candidate = dict(payload, discount=float(point['discount']))
            candidate['model_file'] = 'models/best_model.pkl'
            cur.execute("""INSERT INTO retail.scenario_results
                (scenario_id, run_no, run_type, model_id, point_no, input_values,
                 sales_amount, predicted_profit, is_baseline, is_best)
                VALUES (%s, 1, 'sweep', NULL, %s, %s::jsonb, %s, %s, false, false)""",
                (sid, i, json.dumps(candidate, ensure_ascii=False, default=str),
                 point['sales'], point['profit']))
        return sid


def history():
    import pandas as pd
    with connection() as conn, conn.cursor() as cur:
        cur.execute("""SELECT prediction_id, created_at, calculated_sales,
            predicted_margin, predicted_profit, model_version, input_data
            FROM retail.prediction_history
            ORDER BY created_at DESC LIMIT 200""")
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def scenarios():
    import pandas as pd
    with connection() as conn, conn.cursor() as cur:
        cur.execute("""SELECT s.scenario_id, s.name, s.created_at,
            COUNT(r.result_id) AS points,
            MAX(r.predicted_profit) AS highest_predicted_profit
            FROM retail.scenarios s
            LEFT JOIN retail.scenario_results r ON r.scenario_id=s.scenario_id
            GROUP BY s.scenario_id, s.name, s.created_at
            ORDER BY s.created_at DESC LIMIT 200""")
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def delete_prediction(prediction_id):
    with connection() as conn, conn.cursor() as cur:
        cur.execute('DELETE FROM retail.prediction_history WHERE prediction_id=%s',
                    (prediction_id,))


def delete_scenario(scenario_id):
    with connection() as conn, conn.cursor() as cur:
        cur.execute('DELETE FROM retail.scenarios WHERE scenario_id=%s', (scenario_id,))