#!/usr/bin/env python3
"""
UK House Price Predictor - Flask Web Application
A comprehensive machine learning application for predicting UK house prices.
"""

import os
import logging
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from house_price_predictor import HousePricePredictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///house_predictor.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize extensions
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Global predictor instance
predictor = None

# Database Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    area = db.Column(db.Float, nullable=False)  # Square meters
    bedrooms = db.Column(db.Integer, nullable=False)
    bathrooms = db.Column(db.Integer, nullable=False)
    age = db.Column(db.Integer, nullable=False)
    location = db.Column(db.String(100), nullable=False)
    property_type = db.Column(db.String(50), nullable=False)
    garage = db.Column(db.String(10), nullable=False)
    garden = db.Column(db.String(10), nullable=False)
    school_rating = db.Column(db.Float, nullable=False)
    crime_rate = db.Column(db.Float, nullable=False)
    transport_links = db.Column(db.Float, nullable=False)
    energy_rating = db.Column(db.String(5), nullable=False)
    postcode = db.Column(db.String(10), nullable=True)
    predicted_price = db.Column(db.Float, nullable=False)  # Price in GBP
    confidence_score = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'area': self.area,
            'bedrooms': self.bedrooms,
            'bathrooms': self.bathrooms,
            'age': self.age,
            'location': self.location,
            'property_type': self.property_type,
            'garage': self.garage,
            'garden': self.garden,
            'school_rating': self.school_rating,
            'crime_rate': self.crime_rate,
            'transport_links': self.transport_links,
            'energy_rating': self.energy_rating,
            'postcode': self.postcode,
            'predicted_price': self.predicted_price,
            'confidence_score': self.confidence_score,
            'created_at': self.created_at.isoformat()
        }

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def _train_model():
    """Train the model if it doesn't exist"""
    global predictor
    try:
        predictor = HousePricePredictor()
        if not os.path.exists('house_price_model.pkl'):
            logger.info("🔄 No existing model found, training new model...")
            predictor.train_model()
            logger.info("✅ Model trained and saved successfully")
        else:
            predictor.load_model()
            logger.info("✅ Loaded existing model")
    except Exception as e:
        logger.error(f"❌ Error training/loading model: {e}")
        raise

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        # Check if user already exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists!', 'error')
            return render_template('register.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered!', 'error')
            return render_template('register.html')
        
        # Create new user
        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        try:
            # Get form data
            features = {
                'area': float(request.form.get('area', 85)),
                'bedrooms': int(request.form.get('bedrooms', 3)),
                'bathrooms': int(request.form.get('bathrooms', 2)),
                'age': int(request.form.get('age', 20)),
                'location': request.form.get('location', 'London'),
                'property_type': request.form.get('property_type', 'Semi-Detached'),
                'garage': request.form.get('garage', 'Yes'),
                'garden': request.form.get('garden', 'Yes'),
                'school_rating': float(request.form.get('school_rating', 7.5)),
                'crime_rate': float(request.form.get('crime_rate', 25.0)),
                'transport_links': float(request.form.get('transport_links', 8.0)),
                'energy_rating': request.form.get('energy_rating', 'C'),
                'postcode': request.form.get('postcode', '')
            }
            
            # Make prediction
            predicted_price = predictor.predict_price(features)
            confidence_score = 85.0  # Mock confidence score
            
            # Save prediction to database
            prediction = Prediction(
                user_id=current_user.id,
                **features,
                predicted_price=predicted_price,
                confidence_score=confidence_score
            )
            
            db.session.add(prediction)
            db.session.commit()
            
            flash(f'Prediction successful! Estimated price: £{predicted_price:,.2f}', 'success')
            return redirect(url_for('view_prediction', prediction_id=prediction.id))
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            db.session.rollback()
            flash('Error making prediction. Please check your inputs.', 'error')
    
    return render_template('predict.html')

@app.route('/prediction/<int:prediction_id>')
@login_required
def view_prediction(prediction_id):
    prediction = Prediction.query.filter_by(id=prediction_id, user_id=current_user.id).first_or_404()
    return render_template('result.html', prediction=prediction)

@app.route('/dashboard')
@login_required
def dashboard():
    total_predictions = Prediction.query.filter_by(user_id=current_user.id).count()
    recent_predictions = Prediction.query.filter_by(user_id=current_user.id)\
        .order_by(Prediction.created_at.desc()).limit(5).all()
    
    return render_template('dashboard.html', 
                         total_predictions=total_predictions,
                         recent_predictions=recent_predictions)

@app.route('/history')
@login_required
def history():
    page = request.args.get('page', 1, type=int)
    predictions = Prediction.query.filter_by(user_id=current_user.id)\
        .order_by(Prediction.created_at.desc())\
        .paginate(page=page, per_page=10, error_out=False)
    
    return render_template('history.html', predictions=predictions)

# API Routes
@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['area', 'bedrooms', 'bathrooms', 'age', 'location', 
                          'property_type', 'garage', 'garden', 'school_rating', 
                          'crime_rate', 'transport_links', 'energy_rating']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Make prediction
        predicted_price = predictor.predict_price(data)
        
        return jsonify({
            'predicted_price': predicted_price,
            'confidence_score': 85.0,
            'currency': 'GBP'
        })
        
    except Exception as e:
        logger.error(f"API prediction error: {e}")
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@app.route('/api/predictions', methods=['GET'])
@login_required
def api_predictions():
    predictions = Prediction.query.filter_by(user_id=current_user.id).all()
    return jsonify([pred.to_dict() for pred in predictions])

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()
    return render_template('500.html'), 500

@app.route('/favicon.ico')
def favicon():
    return '', 204

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        _train_model()
    
    app.run(host='0.0.0.0', port=8000, debug=True)
