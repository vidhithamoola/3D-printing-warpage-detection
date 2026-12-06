import os
import json
import pandas as pd
import numpy as np
import plotly
import plotly.express as px
from flask import Flask, render_template, redirect, url_for, request, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from sklearn.ensemble import RandomForestClassifier
from sqlalchemy import func

app = Flask(__name__)
app.config['SECRET_KEY'] = 'piml_secret_2026'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
db = SQLAlchemy(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'

# User Database Model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(100))

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Initialize Synthetic Physics-Assisted Data
def setup_data():
    if not os.path.exists('am_dataset.csv'):
        # Physics rule: Thermal stress causes warpage at low Temp or high Speed
        temp = np.random.randint(180, 250, 300)
        speed = np.random.randint(30, 80, 300)
        # 1 = Warpage, 0 = Good
        warpage = np.where((temp < 205) | (speed > 72), 1, 0)
        pd.DataFrame({'temp': temp, 'speed': speed, 'warpage': warpage}).to_csv('am_dataset.csv', index=False)
    
    # Create default user for easy login
    if not User.query.filter_by(username='admin').first():
        default_user = User(username='admin', password='admin123')
        db.session.add(default_user)
        db.session.commit()
def train_model(): # <--- Ensure this name is correct
    df = pd.read_csv('am_dataset.csv')
    X = df[['temp', 'speed']]
    y = df['warpage']
    return RandomForestClassifier(n_estimators=100).fit(X, y)
def get_trained_model():
    df = pd.read_csv('am_dataset.csv')
    X = df[['temp', 'speed']]
    y = df['warpage']
    return RandomForestClassifier(n_estimators=100).fit(X, y)

# --- ROUTES ---

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        u, p = request.form.get('u'), request.form.get('p')
        if not User.query.filter_by(username=u).first():
            db.session.add(User(username=u, password=p))
            db.session.commit()
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u, p = request.form.get('u'), request.form.get('p')
        user = User.query.filter_by(username=u).first()
        if user and user.password == p:
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    return render_template('login.html')

# Add this new model to app.py
class Audit(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())
    temp = db.Column(db.Integer)
    speed = db.Column(db.Integer)
    result = db.Column(db.String(50))
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))


@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    prediction = None
    if request.method == 'POST':
        t, s = int(request.form.get('t')), int(request.form.get('s'))
        model = train_model()
        res = model.predict([[t, s]])
        prediction = "FAIL (Warpage Detected)" if res[0] == 1 else "PASS (Optimal Quality)"
        
        db.session.add(Audit(temp=t, speed=s, result=prediction, user_id=current_user.id))
        db.session.commit()

    # Analytics Aggregation for Dashboard
    total = Audit.query.filter_by(user_id=current_user.id).count()
    passed = Audit.query.filter_by(user_id=current_user.id).filter(Audit.result.contains('PASS')).count()
    success_rate = round((passed / total * 100), 1) if total > 0 else 0
    
    # Get last 5 audits for the quick trend
    recent = Audit.query.filter_by(user_id=current_user.id).order_by(Audit.timestamp.desc()).limit(5).all()

    return render_template('dashboard.html', 
                           prediction=prediction, 
                           success_rate=success_rate, 
                           total=total,
                           recent=recent)

@app.route('/reports')
@login_required
def reports():
    # Fetch all previous audits for this user
    user_audits = Audit.query.filter_by(user_id=current_user.id).order_by(Audit.timestamp.desc()).all()
    
    df = pd.read_csv('am_dataset.csv')
    fig = px.density_contour(df, x="temp", y="speed", z="warpage", title="Physics-Assisted Processing Window")
    fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
    graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    
    return render_template('reports.html', graphJSON=graphJSON, audits=user_audits)

@app.route('/analytics')
@login_required
def analytics():
    # 1. Calculate Success Rate
    total_audits = Audit.query.filter_by(user_id=current_user.id).count()
    pass_count = Audit.query.filter_by(user_id=current_user.id).filter(Audit.result.contains('PASS')).count()
    
    success_rate = (pass_count / total_audits * 100) if total_audits > 0 else 0
    
    # 2. Calculate Average Parameters
    avg_temp = db.session.query(func.avg(Audit.temp)).filter(Audit.user_id == current_user.id).scalar() or 0
    avg_speed = db.session.query(func.avg(Audit.speed)).filter(Audit.user_id == current_user.id).scalar() or 0
    
    # 3. Create a Trend Chart (Audits over time)
    # This uses the last 10 audits for a simple bar chart
    recent_audits = Audit.query.filter_by(user_id=current_user.id).order_by(Audit.timestamp.desc()).limit(15).all()
    
    # Prep data for Plotly
    audit_data = {
        'Time': [a.timestamp.strftime('%H:%M') for a in recent_audits][::-1],
        'Temp': [a.temp for a in recent_audits][::-1],
        'Result': [1 if 'PASS' in a.result else 0 for a in recent_audits][::-1]
    }
    
    fig = px.bar(audit_data, x='Time', y='Temp', color='Result', 
                 title="Recent Print Strategy Distribution",
                 color_continuous_scale=['#ff4b2b', '#00f2fe'])
    
    fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)')
    graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    return render_template('analytics.html', 
                           success_rate=round(success_rate, 1), 
                           avg_temp=round(avg_temp, 1), 
                           avg_speed=round(avg_speed, 1),
                           graphJSON=graphJSON)
@app.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('login'))

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        setup_data()
    app.run(debug=True, use_reloader=False)