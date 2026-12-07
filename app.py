import csv
import json
import os
import secrets
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from flask_wtf.csrf import CSRFProtect
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.security import check_password_hash, generate_password_hash

from forms import LoginForm, RegisterForm
from models import User, db

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
STATIC_PLOTS_DIR = OUTPUTS_DIR / "static"
ANIMATIONS_DIR = OUTPUTS_DIR / "animations"

ALLOWED_STATIC_PLOTS = {
    "fig1_rms_histogram.png",
    "fig2_feature_boxplots.png",
    "fig3_centroid_vs_bandwidth.png",
}
ALLOWED_ANIMATIONS = {
    "anim1_cumulative_reveal.html",
    "anim2_subgroup_distribution.html",
}

app = Flask(__name__, instance_relative_config=True)
csrf = CSRFProtect(app)
os.makedirs(app.instance_path, exist_ok=True)
key_file = Path(app.instance_path) / "secret.key"
if not key_file.exists():
    key_file.write_text(secrets.token_hex(32), encoding="utf-8")

app.config["SECRET_KEY"] = (
    os.environ.get("SECRET_KEY") or key_file.read_text(encoding="utf-8").strip()
)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + str(
    Path(app.instance_path) / "app.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = (
    "Please sign in to access the protected AIM-02 research workspace."
)


@login_manager.user_loader
def load_user(user_id):
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


def _read_json_safe(path: Path):
    if not path.is_file():
        return None, f"Missing file: {path.name}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not read {path.name}: {exc}"


def _read_csv_rows_safe(path: Path, max_rows: int = 25):
    if not path.is_file():
        return [], [], f"Missing table: {path.name}"
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            headers = next(reader, [])
            rows = []
            for idx, row in enumerate(reader):
                if idx >= max_rows:
                    break
                rows.append(row)
        return headers, rows, None
    except (OSError, csv.Error) as exc:
        return [], [], f"Could not parse {path.name}: {exc}"


def _load_dashboard_context():
    run_log, run_err = _read_json_safe(TABLES_DIR / "run_log.json")
    clean_json, clean_err = _read_json_safe(TABLES_DIR / "cleaning_summary.json")
    stats_meta, meta_err = _read_json_safe(TABLES_DIR / "stats_meta.json")

    desc_headers, desc_rows, desc_err = _read_csv_rows_safe(
        TABLES_DIR / "descriptive.csv", max_rows=50
    )
    comp_headers, comp_rows, comp_err = _read_csv_rows_safe(
        TABLES_DIR / "compare_normal_vs_anomaly.csv", max_rows=50
    )
    outlier_headers, outlier_rows, outlier_err = _read_csv_rows_safe(
        TABLES_DIR / "outlier_flags.csv", max_rows=20
    )

    errors = [
        e for e in (run_err, clean_err, meta_err, desc_err, comp_err, outlier_err) if e
    ]

    static_figures = [
        {
            "filename": "fig1_rms_histogram.png",
            "title": "Figure 1: RMS Distribution",
            "question": "How is RMS acoustic energy distributed across the filtered subset?",
        },
        {
            "filename": "fig2_feature_boxplots.png",
            "title": "Figure 2: Feature Boxplots & Spread",
            "question": "How do feature medians, IQR spread, and outliers behave across groups?",
        },
        {
            "filename": "fig3_centroid_vs_bandwidth.png",
            "title": "Figure 3: Spectral Centroid vs. Bandwidth",
            "question": "How do spectral centroid and bandwidth co-vary across acoustic states?",
        },
    ]

    animations = [
        {
            "filename": "anim1_cumulative_reveal.html",
            "title": "Animation 1: Cumulative Observation Reveal",
            "description": "Progressive reveal of observations with playback controls.",
        },
        {
            "filename": "anim2_subgroup_distribution.html",
            "title": "Animation 2: Subgroup Distribution Progression",
            "description": "Comparison progression across subgroups with playback controls.",
        },
    ]

    return {
        "topic_id": "AIM-02",
        "pillar": "Pillar 6: AI and Predictive Maintenance — Acoustic Anomaly Detection",
        "run_log": run_log,
        "cleaning_summary": clean_json,
        "stats_meta": stats_meta,
        "desc_headers": desc_headers,
        "desc_rows": desc_rows,
        "comp_headers": comp_headers,
        "comp_rows": comp_rows,
        "outlier_headers": outlier_headers,
        "outlier_rows": outlier_rows,
        "static_figures": static_figures,
        "animations": animations,
        "data_errors": errors,
    }


@app.route("/")
def home():
    return render_template(
        "home.html",
        topic_id="AIM-02",
        pillar="Pillar 6: AI and Predictive Maintenance",
    )


@app.route("/about")
def about():
    return render_template("about.html", topic_id="AIM-02")


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = RegisterForm()
    if form.validate_on_submit():
        normalized_email = form.email.data.strip().lower()
        existing_user = User.query.filter_by(email=normalized_email).first()
        if existing_user:
            flash(
                "An account with that email already exists. Please sign in instead.",
                "error",
            )
            return render_template("register.html", form=form)

        try:
            hashed_pw = generate_password_hash(form.password.data)
            user = User(email=normalized_email, password=hashed_pw)
            db.session.add(user)
            db.session.commit()
            flash("Account created successfully. Please sign in to continue.", "success")
            return redirect(url_for("login"))
        except SQLAlchemyError:
            db.session.rollback()
            flash("Unable to register account due to a database error.", "error")

    return render_template("register.html", form=form)


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = LoginForm()
    if form.validate_on_submit():
        normalized_email = form.email.data.strip().lower()
        user = User.query.filter_by(email=normalized_email).first()
        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash("Signed in to the AIM-02 Research Dashboard.", "success")
            next_page = request.args.get("next")
            if next_page and next_page.startswith("/"):
                return redirect(next_page)
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "error")

    return render_template("login.html", form=form)


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return render_template("logout_confirm.html")


@app.route("/dashboard")
@login_required
def dashboard():
    ctx = _load_dashboard_context()
    return render_template("dashboard.html", **ctx)


@app.route("/dataset")
@login_required
def dataset():
    ctx = _load_dashboard_context()
    extra_tables = [
        "compare_source_vs_target.csv",
        "correlation_pearson_all.csv",
        "correlation_pearson_normal.csv",
        "correlation_pearson_anomaly.csv",
        "correlation_spearman_all.csv",
        "group_by_domain.csv",
        "group_by_label.csv",
    ]
    loaded_tables = []
    for name in extra_tables:
        h, r, err = _read_csv_rows_safe(TABLES_DIR / name, max_rows=30)
        loaded_tables.append({"name": name, "headers": h, "rows": r, "error": err})
    ctx["loaded_tables"] = loaded_tables
    return render_template("dataset.html", **ctx)


@app.route("/run-analysis", methods=["POST"])
@login_required
def run_analysis():
    reextract = request.form.get("reextract") == "1"
    try:
        from analysis.pipeline import run_pipeline

        result = run_pipeline(reextract=reextract)
        if result.get("ok"):
            flash(
                f"Pipeline completed in {result.get('total_seconds', '?')}s.", "success"
            )
        else:
            flash(
                f"Pipeline reported an issue: {result.get('error') or 'Unknown error'}",
                "error",
            )
        for note in result.get("notes", []):
            flash(f"Note: {note}", "info")
    except Exception as exc:
        flash(f"Pipeline execution error: {exc}", "error")

    return redirect(url_for("dashboard"))


@app.route("/protected/outputs/static/<filename>")
@login_required
def serve_static_plot(filename):
    if filename not in ALLOWED_STATIC_PLOTS:
        abort(404)
    target = STATIC_PLOTS_DIR / filename
    if not target.is_file():
        abort(404)
    return send_from_directory(STATIC_PLOTS_DIR, filename)


@app.route("/protected/outputs/animations/<filename>")
@login_required
def serve_animation(filename):
    if filename not in ALLOWED_ANIMATIONS:
        abort(404)
    target = ANIMATIONS_DIR / filename
    if not target.is_file():
        abort(404)
    return send_from_directory(ANIMATIONS_DIR, filename)


@app.route("/protected/outputs/tables/<filename>")
@login_required
def serve_table(filename):
    safe_name = Path(filename).name
    target = TABLES_DIR / safe_name
    if safe_name != filename or not target.is_file():
        abort(404)
    return send_from_directory(TABLES_DIR, safe_name, as_attachment=True)


with app.app_context():
    db.create_all()


if __name__ == "__main__":
    app.run(debug=True)
