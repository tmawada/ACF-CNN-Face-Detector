"""
SmallCNN Face Detection Model
A lightweight CNN architecture for face detection.
"""
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import average_precision_score


class SmallCNN(nn.Module):
    """
    Lightweight CNN for face detection.
    
    Architecture:
        Conv2d(3→32, 3x3) → ReLU → MaxPool2d
        Conv2d(32→64, 3x3) → ReLU → MaxPool2d
        Conv2d(64→128, 3x3) → ReLU → AdaptiveAvgPool2d(4x4)
        Flatten → Linear(2048→256) → ReLU → Dropout(0.4) → Linear(256→2)
    
    Input: (N, 3, H, W) RGB images (normalized to [0, 1])
    Output: (N, 2) logits [non-face, face]
    """
    
    def __init__(self, in_channels=3, num_classes=2):
        super(SmallCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Conv Block 1: 3 → 32 channels
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 2: 32 → 64 channels
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 3: 64 → 128 channels
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
    
    def forward(self, x):
        """Forward pass"""
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def train_model(self, train_loader, val_loader, epochs=15, learning_rate=0.0001, 
                   weight_decay=0.00001):
        """
        Train the model.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            epochs: Number of training epochs
            learning_rate: Learning rate
            weight_decay: L2 regularization parameter
            
        Returns:
            Dictionary with training history
        """
        # Calculate class weights
        train_dataset = train_loader.dataset
        y_train = train_dataset.tensors[1].numpy()
        total = len(y_train)
        pos = int((y_train == 1).sum())
        neg = total - pos
        pos_weight = float(total) / (2.0 * pos) if pos > 0 else 1.0
        neg_weight = float(total) / (2.0 * neg) if neg > 0 else 1.0
        class_weights = torch.tensor([neg_weight, pos_weight], dtype=torch.float32).to(self.device)
        
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate, weight_decay=weight_decay)
        
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 
                  'val_f_beta': [], 'val_map': []}
        
        best_f_beta = 0.0
        best_epoch = -1
        patience = 5
        no_improve = 0
        
        for epoch in range(epochs):
            print(f"\n{'='*80}")
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"{'='*80}")
            
            # Training phase
            train_loss, train_acc = self._train_epoch(train_loader, criterion, optimizer, epoch, epochs)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # Validation phase
            if val_loader is not None:
                val_metrics = self._validate_epoch(val_loader, criterion, epoch, epochs)
                history['val_loss'].append(val_metrics['loss'])
                history['val_acc'].append(val_metrics['acc'])
                history['val_f_beta'].append(val_metrics['f_beta'])
                history['val_map'].append(val_metrics['map'])
                
                # Track best model
                if val_metrics['f_beta'] > best_f_beta:
                    best_f_beta = val_metrics['f_beta']
                    best_epoch = epoch
                    no_improve = 0
                    print(f"\n✓ New best model (F-beta: {best_f_beta:.4f})")
                else:
                    no_improve += 1
                    print(f"\nNo improvement for {no_improve} epoch(s)")
                
                # Early stopping
                if no_improve >= patience:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                    print(f"Best epoch: {best_epoch + 1} with F-beta: {best_f_beta:.4f}")
                    break
        
        return history
    
    def _train_epoch(self, train_loader, criterion, optimizer, epoch, total_epochs):
        """Train for one epoch"""
        self.train()
        epoch_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(train_loader, desc=f"Training {epoch+1}/{total_epochs}", ncols=100)
        for batch_X, batch_y in pbar:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)
            
            outputs = self(batch_X)
            loss = criterion(outputs, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        avg_loss = epoch_loss / len(train_loader)
        epoch_acc = 100 * (all_preds == all_labels).mean()
        
        tp = ((all_preds == 1) & (all_labels == 1)).sum()
        fp = ((all_preds == 1) & (all_labels == 0)).sum()
        fn = ((all_preds == 0) & (all_labels == 1)).sum()
        
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        
        print(f"  Train Loss: {avg_loss:.4f}, Acc: {epoch_acc:.2f}%")
        print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        return avg_loss, epoch_acc
    
    def _validate_epoch(self, val_loader, criterion, epoch, total_epochs):
        """Validate for one epoch"""
        self.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Validation {epoch+1}/{total_epochs}", ncols=100)
            for batch_X, batch_y in pbar:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                
                probs = torch.softmax(outputs, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())
                
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100 * (all_preds == all_labels).mean()
        
        tp = ((all_preds == 1) & (all_labels == 1)).sum()
        fp = ((all_preds == 1) & (all_labels == 0)).sum()
        fn = ((all_preds == 0) & (all_labels == 1)).sum()
        
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        
        beta = 0.5
        f_beta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-6)
        
        map_score = average_precision_score(all_labels, all_probs)
        
        print(f"  Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.2f}%")
        print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        print(f"  F-beta: {f_beta:.4f}, mAP: {map_score:.4f}")
        
        return {
            'loss': avg_val_loss,
            'acc': val_acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'f_beta': f_beta,
            'map': map_score
        }
    
    def predict(self, images):
        """
        Predict on batch of images.
        
        Args:
            images: numpy array of shape (N, 3, H, W) or torch tensor
            
        Returns:
            numpy array of confidence scores for face class
        """
        self.eval()
        
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images).float()
        
        images = images.to(self.device)
        
        with torch.no_grad():
            outputs = self(images)
            probs = torch.softmax(outputs, dim=1)
            scores = probs[:, 1].cpu().numpy()
        
        return scores
    
    def save(self, filepath):
        """Save model weights"""
        torch.save({
            'model_state_dict': self.state_dict(),
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model weights"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.eval()
        print(f"Model loaded from {filepath}")
