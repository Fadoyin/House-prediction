#!/usr/bin/env python3
"""
UK House Price Predictor - Machine Learning Model
A comprehensive machine learning application for predicting UK house prices.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HousePricePredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        self.trained = False
        
    def generate_sample_data(self, n_samples=10000):
        """Generate sample UK house data for training"""
        np.random.seed(42)
        
        # UK-specific locations with realistic property counts
        uk_locations = [
            'London', 'Birmingham', 'Manchester', 'Liverpool', 'Leeds', 'Sheffield',
            'Bristol', 'Nottingham', 'Leicester', 'Coventry', 'Bradford', 'Cardiff',
            'Belfast', 'Newcastle', 'Brighton', 'Hull', 'Plymouth', 'Stoke-on-Trent',
            'Wolverhampton', 'Derby', 'Swansea', 'Southampton', 'Salford', 'Aberdeen',
            'Westminster', 'Portsmouth', 'York', 'Peterborough', 'Dundee', 'Lancaster',
            'Oxford', 'Cambridge', 'Norwich', 'Preston', 'St Albans', 'Newport',
            'Central Bedfordshire', 'Telford', 'Wakefield', 'Exeter', 'Eastbourne',
            'Ipswich', 'Guildford', 'Gloucester', 'Chelmsford', 'Chester', 'Reading',
            'Blackpool', 'Huddersfield', 'Middlesbrough', 'Bolton', 'Stockport',
            'Oldham', 'Rochdale', 'Solihull', 'Sutton Coldfield', 'Northampton',
            'Kingston upon Hull', 'Southend-on-Sea', 'Mansfield', 'Swindon', 'Grimsby',
            'Crewe', 'Scunthorpe', 'Wigan', 'Burnley', 'Barrow-in-Furness'
        ]
        
        # Generate sample data
        data = {
            'area': np.random.normal(85, 35, n_samples),  # Square meters
            'bedrooms': np.random.randint(1, 6, n_samples),
            'bathrooms': np.random.randint(1, 4, n_samples),
            'age': np.random.randint(0, 120, n_samples),  # UK houses can be very old
            'location': np.random.choice(uk_locations, n_samples),
            'property_type': np.random.choice(['Detached', 'Semi-Detached', 'Terraced', 'Flat/Apartment'], n_samples),
            'garage': np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4]),
            'garden': np.random.choice(['Yes', 'No'], n_samples, p=[0.8, 0.2]),
            'school_rating': np.random.uniform(1, 10, n_samples),
            'crime_rate': np.random.uniform(5, 50, n_samples),
            'transport_links': np.random.uniform(3, 10, n_samples),
            'energy_rating': np.random.choice(['A', 'B', 'C', 'D', 'E', 'F', 'G'], n_samples, p=[0.05, 0.15, 0.25, 0.25, 0.15, 0.10, 0.05]),
            'postcode': np.random.choice(['', 'SW1A 1AA', 'M1 1AA', 'B1 1AA', 'LS1 1AA', 'G1 1AA', 'EH1 1AA'], n_samples, p=[0.7, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])  # Optional postcode
        }
        
        df = pd.DataFrame(data)
        
        # UK-specific location multipliers (based on real market data)
        location_multipliers = {
            'London': 2.5, 'Westminster': 3.0, 'Birmingham': 0.8, 'Manchester': 1.2,
            'Liverpool': 0.7, 'Leeds': 0.9, 'Sheffield': 0.8, 'Bristol': 1.3,
            'Nottingham': 0.7, 'Leicester': 0.7, 'Coventry': 0.8, 'Bradford': 0.6,
            'Cardiff': 0.9, 'Belfast': 0.6, 'Newcastle': 0.7, 'Brighton': 1.4,
            'Hull': 0.5, 'Plymouth': 0.8, 'Stoke-on-Trent': 0.5, 'Wolverhampton': 0.6,
            'Derby': 0.7, 'Swansea': 0.7, 'Southampton': 1.0, 'Salford': 1.1,
            'Aberdeen': 1.1, 'Portsmouth': 0.9, 'York': 1.0, 'Peterborough': 0.8,
            'Dundee': 0.8, 'Lancaster': 0.8, 'Oxford': 1.8, 'Cambridge': 1.7,
            'Norwich': 0.9, 'Preston': 0.7, 'St Albans': 1.5, 'Newport': 0.7,
            'Telford': 0.6, 'Wakefield': 0.7, 'Exeter': 1.0, 'Eastbourne': 0.9,
            'Ipswich': 0.8, 'Guildford': 1.4, 'Gloucester': 0.8, 'Chelmsford': 1.2,
            'Chester': 1.0, 'Reading': 1.3, 'Blackpool': 0.5, 'Huddersfield': 0.7,
            'Middlesbrough': 0.5, 'Bolton': 0.7, 'Stockport': 1.0, 'Oldham': 0.6,
            'Rochdale': 0.6, 'Solihull': 1.1, 'Sutton Coldfield': 1.2, 'Northampton': 0.8,
            'Kingston upon Hull': 0.5, 'Southend-on-Sea': 0.9, 'Mansfield': 0.6,
            'Swindon': 0.8, 'Grimsby': 0.5, 'Crewe': 0.6, 'Scunthorpe': 0.5,
            'Wigan': 0.6, 'Burnley': 0.5, 'Barrow-in-Furness': 0.5
        }
        
        # Property type multipliers
        property_type_multipliers = {
            'Detached': 1.3, 'Semi-Detached': 1.0, 'Terraced': 0.8, 'Flat/Apartment': 0.7
        }
        
        # Energy rating multipliers (EPC ratings)
        energy_rating_multipliers = {
            'A': 1.1, 'B': 1.05, 'C': 1.0, 'D': 0.95, 'E': 0.9, 'F': 0.85, 'G': 0.8
        }
        
        # Calculate base price in GBP
        base_price = df['area'] * 3000  # Base price per square meter in GBP
        
        # Apply location multiplier
        df['location_multiplier'] = df['location'].map(location_multipliers)
        df['price'] = base_price * df['location_multiplier']
        
        # Apply property type multiplier
        df['property_type_multiplier'] = df['property_type'].map(property_type_multipliers)
        df['price'] *= df['property_type_multiplier']
        
        # Apply energy rating multiplier
        df['energy_rating_multiplier'] = df['energy_rating'].map(energy_rating_multipliers)
        df['price'] *= df['energy_rating_multiplier']
        
        # Add garage boost
        garage_boost = np.where(df['garage'] == 'Yes', 15000, 0)
        df['price'] += garage_boost
        
        # Add garden boost
        garden_boost = np.where(df['garden'] == 'Yes', 10000, 0)
        df['price'] += garden_boost
        
        # Age factor (older houses can be more expensive due to character)
        age_factor = np.where(df['age'] > 50, 1.1, np.where(df['age'] > 100, 1.2, 1.0))
        df['price'] *= age_factor
        
        # School rating impact
        school_impact = (df['school_rating'] - 5) * 5000
        df['price'] += school_impact
        
        # Crime rate impact
        crime_penalty = (df['crime_rate'] - 25) * -200
        df['price'] += crime_penalty
        
        # Transport links impact
        transport_impact = (df['transport_links'] - 6) * 8000
        df['price'] += transport_impact
        
        # Ensure minimum price
        df['price'] = np.maximum(df['price'], 50000)
        
        # Add some noise to make it more realistic
        df['price'] += np.random.normal(0, np.abs(df['price']) * 0.1, n_samples)
        
        # Clean up temporary columns
        df = df.drop(['location_multiplier', 'property_type_multiplier', 'energy_rating_multiplier'], axis=1)
        
        return df
    
    def preprocess_data(self, df, is_training=True):
        """Preprocess the data for machine learning"""
        df_processed = df.copy()
        
        # Encode categorical variables
        categorical_columns = ['location', 'property_type', 'garage', 'garden', 'energy_rating']
        
        # Handle postcode separately (optional field)
        if 'postcode' in df_processed.columns:
            # For postcode, we'll use a simple encoding based on the first part
            df_processed['postcode_area'] = df_processed['postcode'].apply(
                lambda x: x.split(' ')[0] if x and ' ' in x else 'Unknown'
            )
            categorical_columns.append('postcode_area')
            
            # Remove the original postcode column to avoid scaling issues
            df_processed = df_processed.drop('postcode', axis=1)
        elif 'postcode_area' in df_processed.columns:
            # If postcode_area already exists (from predict_price function), add it to categorical columns
            categorical_columns.append('postcode_area')
        
        # Encode all categorical variables
        for col in categorical_columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df_processed[col] = self.label_encoders[col].fit_transform(df_processed[col])
            else:
                # Handle unseen labels during prediction
                if is_training:
                    df_processed[col] = self.label_encoders[col].transform(df_processed[col])
                else:
                    # For prediction, handle unseen labels by using the most common label
                    try:
                        df_processed[col] = self.label_encoders[col].transform(df_processed[col])
                    except ValueError as e:
                        # If label not seen during training, use the most common label (index 0)
                        logger.warning(f"Unseen label in {col}, using default encoding: {e}")
                        df_processed[col] = 0
        
        return df_processed
    
    def train_model(self):
        """Train the machine learning model"""
        logger.info("🔄 Generating training data...")
        
        # Generate sample data
        df = self.generate_sample_data(n_samples=15000)
        
        logger.info("🔄 Preprocessing data...")
        
        # Preprocess data
        df_processed = self.preprocess_data(df, is_training=True)
        
        # Define feature columns (exclude price and any temporary columns)
        self.feature_columns = [col for col in df_processed.columns if col != 'price']
        
        # Prepare features and target
        X = df_processed[self.feature_columns]
        y = df_processed['price']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info("🔄 Training models...")
        
        # Train multiple models
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Linear Regression': LinearRegression()
        }
        
        best_model = None
        best_score = -1
        best_name = ''
        
        for name, model in models.items():
            logger.info(f"🔄 Training {name}...")
            
            if name == 'Linear Regression':
                # Linear regression doesn't need scaling
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            else:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            
            logger.info(f"✅ {name} - R²: {r2:.4f}, RMSE: £{rmse:,.2f}, MAE: £{mae:,.2f}")
            
            if r2 > best_score:
                best_score = r2
                best_model = model
                best_name = name
        
        # Store the best model
        self.model = best_model
        self.trained = True
        
        logger.info(f"🏆 Best model: {best_name}")
        logger.info(f"🏆 Best R² Score: {best_score:.4f}")
        
        # Save model and preprocessors
        self.save_model()
        
        logger.info("✅ Model trained and saved successfully")
    
    def save_model(self):
        """Save the trained model and preprocessors"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns,
            'trained': self.trained
        }
        
        with open('house_price_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self):
        """Load the trained model and preprocessors"""
        try:
            with open('house_price_model.pkl', 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_encoders = model_data['label_encoders']
            self.feature_columns = model_data['feature_columns']
            self.trained = model_data['trained']
            
            logger.info("Model loaded from house_price_model.pkl")
            
        except FileNotFoundError:
            logger.error("Model file not found. Please train the model first.")
            raise
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def predict_price(self, features):
        """Predict house price for given features"""
        if not self.trained:
            raise ValueError("Model must be trained before making predictions!")
        
        # Convert features to DataFrame
        if isinstance(features, dict):
            df_features = pd.DataFrame([features])
        else:
            df_features = pd.DataFrame([features])
        
        # Handle postcode if present
        if 'postcode' in df_features.columns:
            df_features['postcode_area'] = df_features['postcode'].apply(
                lambda x: x.split(' ')[0] if x and ' ' in x else 'Unknown'
            )
            # Remove the original postcode column
            df_features = df_features.drop('postcode', axis=1)
        
        # Ensure all required columns are present
        for col in self.feature_columns:
            if col not in df_features.columns:
                df_features[col] = 0
        
        df_features = df_features[self.feature_columns]
        
        # Preprocess features
        df_processed = self.preprocess_data(df_features, is_training=False)
        
        # Make prediction
        if isinstance(self.model, LinearRegression):
            prediction = self.model.predict(df_processed)[0]
        else:
            df_scaled = self.scaler.transform(df_processed)
            prediction = self.model.predict(df_scaled)[0]
        
        return max(prediction, 0)  # Ensure non-negative price

if __name__ == "__main__":
    # Example usage
    predictor = HousePricePredictor()
    predictor.train_model()
    
    # Test prediction
    test_features = {
        'area': 85,
        'bedrooms': 3,
        'bathrooms': 2,
        'age': 20,
        'location': 'London',
        'property_type': 'Semi-Detached',
        'garage': 'Yes',
        'garden': 'Yes',
        'school_rating': 8.5,
        'crime_rate': 25.0,
        'transport_links': 9.0,
        'energy_rating': 'C',
        'postcode': 'SW1A 1AA'
    }
    
    predicted_price = predictor.predict_price(test_features)
    print(f"Predicted price: £{predicted_price:,.2f}")
