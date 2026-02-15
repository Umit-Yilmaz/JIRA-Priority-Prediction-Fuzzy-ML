"""
Approach 3: Hybrid CNN + LazyPredict
BERT Embeddings (768) + Fuzzy Features (6) → CNN Feature Extractor (32) → LazyPredict
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import joblib
import json

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import (
    TRAIN_CSV_PATH, VAL_CSV_PATH,
    TRAIN_EMBEDDINGS_PATH, VAL_EMBEDDINGS_PATH,
    APPROACH3_DIR, RANDOM_SEED,
    setup_logging
)
from utils import set_random_seed

logger = setup_logging()
set_random_seed(RANDOM_SEED)


def create_fuzzy_features(df: pd.DataFrame, embeddings: np.ndarray, urgency_model=None, impact_model=None, scaler=None):
    """
    Create 6 fuzzy features
    
    Returns:
        6-dimensional fuzzy features
    """
    logger.info("\nCreating fuzzy features...")
    
    fuzzy_features = []
    
    # 1-2: Urgency and Impact scores from BERT (if models provided)
    if urgency_model is not None and impact_model is not None and scaler is not None:
        embeddings_scaled = scaler.transform(embeddings)
        urgency_scores = urgency_model.predict(embeddings_scaled)
        impact_scores = impact_model.predict(embeddings_scaled)
    else:
        # Train simple extractors
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        
        scaler = StandardScaler()
        embeddings_scaled = scaler.fit_transform(embeddings)
        
        urgency_encoder = LabelEncoder()
        impact_encoder = LabelEncoder()
        
        y_urgency = pd.Series(df['URGENCY'].values).fillna('Unknown')
        y_impact = pd.Series(df['IMPACT'].values).fillna('Unknown')
        
        y_urgency_encoded = urgency_encoder.fit_transform(y_urgency)
        y_impact_encoded = impact_encoder.fit_transform(y_impact)
        
        y_urgency_norm = y_urgency_encoded / (len(urgency_encoder.classes_) - 1)
        y_impact_norm = y_impact_encoded / (len(impact_encoder.classes_) - 1)
        
        urgency_model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
        impact_model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
        
        urgency_model.fit(embeddings_scaled, y_urgency_norm)
        impact_model.fit(embeddings_scaled, y_impact_norm)
        
        urgency_scores = urgency_model.predict(embeddings_scaled)
        impact_scores = impact_model.predict(embeddings_scaled)
        
        # Save models for validation set
        joblib.dump(urgency_model, APPROACH3_DIR / "urgency_model.pkl")
        joblib.dump(impact_model, APPROACH3_DIR / "impact_model.pkl")
        joblib.dump(scaler, APPROACH3_DIR / "scaler.pkl")
    
    fuzzy_features.append(urgency_scores)
    fuzzy_features.append(impact_scores)
    
    # 3-4: Categorical urgency and impact
    urgency_map = {'Low': 0.2, 'Medium': 0.5, 'High': 0.8}
    impact_map = {
        'No Critical Affect': 0.1,
        'Affects Some Users': 0.4,
        'Affects Most Users': 0.7,
        'All Business Stop': 0.95
    }
    
    urgency_cat = df['URGENCY'].map(urgency_map).fillna(0.5).values
    impact_cat = df['IMPACT'].map(impact_map).fillna(0.5).values
    
    fuzzy_features.append(urgency_cat)
    fuzzy_features.append(impact_cat)
    
    # 5-6: Text complexity and engagement
    fuzzy_features.append(df['text_complexity'].values)
    fuzzy_features.append(df['engagement_score'].values)
    
    fuzzy_features = np.column_stack(fuzzy_features)
    
    logger.info(f"  Fuzzy features shape: {fuzzy_features.shape}")
    
    return fuzzy_features, urgency_model, impact_model, scaler


def build_cnn_feature_extractor(input_dim=774, output_dim=32):
    """
    Build 1D CNN for feature extraction using PyTorch
    
    Args:
        input_dim: 768 (BERT) + 6 (fuzzy) = 774
        output_dim: Compressed features (32)
        
    Returns:
        PyTorch model
    """
    import torch
    import torch.nn as nn
    
    logger.info("\n" + "=" * 80)
    logger.info("BUILDING CNN FEATURE EXTRACTOR (PyTorch)")
    logger.info("=" * 80)
    logger.info(f"  Input: {input_dim} dimensions")
    logger.info(f"  Output: {output_dim} dimensions")
    
    class CNNEncoder(nn.Module):
        def __init__(self, input_dim, output_dim):
            super(CNNEncoder, self).__init__()
            
            self.conv1 = nn.Conv1d(1, 128, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm1d(128)
            self.pool1 = nn.MaxPool1d(2)
            self.dropout1 = nn.Dropout(0.3)
            
            self.conv2 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(64)
            
            # Calculate size after pooling
            pooled_size = input_dim // 2
            
            self.fc1 = nn.Linear(64 * pooled_size, 64)
            self.dropout2 = nn.Dropout(0.3)
            self.fc2 = nn.Linear(64, output_dim)
            
        def forward(self, x):
            # x shape: (batch, input_dim)
            x = x.unsqueeze(1)  # (batch, 1, input_dim)
            
            x = torch.relu(self.bn1(self.conv1(x)))
            x = self.pool1(x)
            x = self.dropout1(x)
            
            x = torch.relu(self.bn2(self.conv2(x)))
            
            # Global max pooling
            x = torch.max(x, dim=2)[0]  # (batch, 64)
            
            # Flatten and dense layers
            x = torch.relu(self.fc1(x))
            x = self.dropout2(x)
            x = torch.relu(self.fc2(x))
            
            return x
    
    model = CNNEncoder(input_dim, output_dim)
    
    logger.info("✓ CNN architecture created (PyTorch)")
    logger.info(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model


def train_cnn_autoencoder(X_train, X_val, output_dim=32, epochs=10):
    """
    Train CNN as autoencoder for unsupervised feature extraction using PyTorch
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING CNN AUTOENCODER (PyTorch)")
    logger.info("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"  Using device: {device}")
    
    input_dim = X_train.shape[1]
    
    # Encoder
    class CNNEncoder(nn.Module):
        def __init__(self, input_dim, output_dim):
            super(CNNEncoder, self).__init__()
            
            self.conv1 = nn.Conv1d(1, 128, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm1d(128)
            self.pool1 = nn.MaxPool1d(2)
            self.dropout1 = nn.Dropout(0.3)
            
            self.conv2 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(64)
            
            # After global max pooling, we'll have 64 features
            self.fc1 = nn.Linear(64, output_dim)
            
        def forward(self, x):
            x = x.unsqueeze(1)  # (batch, 1, input_dim)
            x = torch.relu(self.bn1(self.conv1(x)))
            x = self.pool1(x)
            x = self.dropout1(x)
            x = torch.relu(self.bn2(self.conv2(x)))
            
            # Global max pooling
            x = torch.max(x, dim=2)[0]  # (batch, 64)
            
            # Final dense layer
            x = torch.relu(self.fc1(x))
            
            return x
    
    # Decoder
    class CNNDecoder(nn.Module):
        def __init__(self, output_dim, input_dim):
            super(CNNDecoder, self).__init__()
            
            self.fc1 = nn.Linear(output_dim, 64)
            self.dropout1 = nn.Dropout(0.3)
            self.fc2 = nn.Linear(64, 128)
            self.fc3 = nn.Linear(128, input_dim)
            
        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = self.dropout1(x)
            x = torch.relu(self.fc2(x))
            x = self.fc3(x)
            return x
    
    encoder = CNNEncoder(input_dim, output_dim).to(device)
    decoder = CNNDecoder(output_dim, input_dim).to(device)
    
    # Autoencoder
    class Autoencoder(nn.Module):
        def __init__(self, encoder, decoder):
            super(Autoencoder, self).__init__()
            self.encoder = encoder
            self.decoder = decoder
            
        def forward(self, x):
            encoded = self.encoder(x)
            decoded = self.decoder(encoded)
            return decoded
    
    autoencoder = Autoencoder(encoder, decoder).to(device)
    
    # Prepare data
    X_train_tensor = torch.FloatTensor(X_train)
    X_val_tensor = torch.FloatTensor(X_val)
    
    train_dataset = TensorDataset(X_train_tensor, X_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, X_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # Training
    criterion = nn.MSELoss()
    optimizer = optim.Adam(autoencoder.parameters(), lr=0.001)
    
    logger.info("\nTraining autoencoder...")
    
    for epoch in range(epochs):
        autoencoder.train()
        train_loss = 0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = autoencoder(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        autoencoder.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                outputs = autoencoder(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        if (epoch + 1) % 2 == 0:
            logger.info(f"  Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    logger.info(f"✓ Training complete")
    logger.info(f"  Final train loss: {train_loss:.4f}")
    logger.info(f"  Final val loss: {val_loss:.4f}")
    
    return encoder


def main():
    """
    Train and evaluate Hybrid CNN + LazyPredict
    """
    import torch
    
    logger.info("\n" + "=" * 80)
    logger.info("APPROACH 3: HYBRID CNN + LAZYPREDICT")
    logger.info("=" * 80)
    
    # Load data
    logger.info("\nLoading datasets...")
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    val_df = pd.read_csv(VAL_CSV_PATH)
    
    logger.info(f"  Train: {len(train_df):,} samples")
    logger.info(f"  Val:   {len(val_df):,} samples")
    
    # Load BERT embeddings
    logger.info("\nLoading BERT embeddings...")
    train_embeddings = np.load(TRAIN_EMBEDDINGS_PATH)
    val_embeddings = np.load(VAL_EMBEDDINGS_PATH)
    
    logger.info(f"  Train: {train_embeddings.shape}")
    logger.info(f"  Val:   {val_embeddings.shape}")
    
    # Create fuzzy features
    train_fuzzy, urgency_model, impact_model, scaler = create_fuzzy_features(
        train_df, train_embeddings
    )
    val_fuzzy, _, _, _ = create_fuzzy_features(
        val_df, val_embeddings, urgency_model, impact_model, scaler
    )
    
    # Concatenate BERT + Fuzzy
    logger.info("\nConcatenating BERT embeddings + Fuzzy features...")
    train_combined = np.concatenate([train_embeddings, train_fuzzy], axis=1)
    val_combined = np.concatenate([val_embeddings, val_fuzzy], axis=1)
    
    logger.info(f"  Train combined: {train_combined.shape}")
    logger.info(f"  Val combined: {val_combined.shape}")
    
    # Train CNN feature extractor
    logger.info("\nTraining CNN feature extractor...")
    cnn_encoder = train_cnn_autoencoder(train_combined, val_combined, output_dim=32, epochs=10)
    
    # Save CNN
    torch.save(cnn_encoder.state_dict(), APPROACH3_DIR / "cnn_encoder.pth")
    logger.info(f"✓ CNN encoder saved")
    
    # Extract compressed features
    logger.info("\nExtracting compressed features...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_encoder.eval()
    
    with torch.no_grad():
        train_compressed = cnn_encoder(torch.FloatTensor(train_combined).to(device)).cpu().numpy()
        val_compressed = cnn_encoder(torch.FloatTensor(val_combined).to(device)).cpu().numpy()
    
    logger.info(f"  Train compressed: {train_compressed.shape}")
    logger.info(f"  Val compressed: {val_compressed.shape}")
    
    # Run LazyPredict on compressed features
    logger.info("\nRunning LazyPredict on compressed features...")
    
    try:
        from lazypredict.Supervised import LazyClassifier
        
        train_y = train_df['PRIORITY_ENCODED'].values
        val_y = val_df['PRIORITY_ENCODED'].values
        
        clf = LazyClassifier(verbose=0, ignore_warnings=True)
        models, predictions = clf.fit(train_compressed, val_compressed, train_y, val_y)
        
        logger.info("\n✓ LazyPredict completed!")
        logger.info(f"\nTested {len(models)} models")
        
        # Display top 5
        logger.info("\n" + "=" * 80)
        logger.info("TOP 5 MODELS (Compressed Features)")
        logger.info("=" * 80)
        
        top_models = models.sort_values('Accuracy', ascending=False).head(5)
        
        for idx, (model_name, row) in enumerate(top_models.iterrows(), 1):
            logger.info(f"\n{idx}. {model_name}")
            logger.info(f"   Accuracy: {row['Accuracy']:.4f}")
            logger.info(f"   F1 Score: {row.get('F1 Score', 'N/A')}")
        
        # Save LazyPredict results
        models.to_csv(APPROACH3_DIR / "lazypredict_results.csv")
        logger.info(f"\n✓ LazyPredict results saved")
        
        # Get best model
        best_model_name = models.sort_values('Accuracy', ascending=False).index[0]
        best_accuracy = models.loc[best_model_name, 'Accuracy']
        
        # Save results
        results = {
            'approach': 'Hybrid CNN + LazyPredict',
            'best_model': best_model_name,
            'accuracy': float(best_accuracy),
            'num_models_tested': len(models),
            'compressed_dim': 32
        }
        
        with open(APPROACH3_DIR / "results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"\n✓ Results saved to {APPROACH3_DIR / 'results.json'}")
        logger.info("✓ Approach 3 (Hybrid CNN) complete!")
        
        return cnn_encoder, results
        
    except Exception as e:
        logger.error(f"Error in LazyPredict: {e}")
        logger.info("Skipping LazyPredict, saving compressed features only")
        
        # Save compressed features
        np.save(APPROACH3_DIR / "train_compressed.npy", train_compressed)
        np.save(APPROACH3_DIR / "val_compressed.npy", val_compressed)
        
        return cnn_encoder, None


if __name__ == "__main__":
    cnn_encoder, results = main()
