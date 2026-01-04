# train_model.py
# Öğrenci Başarı Tahmin Modeli - Eğitim Dosyası

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import joblib
import json

print("="*70)
print("🎓 ÖĞRENCİ BAŞARI TAHMİN MODELİ - TÜBİTAK 2209-A")
print("="*70)
print("\nProje: Yapay Zeka Tabanlı Öğrenci Ders Başarı Tahmin Sistemi")
print("Yazar: Fikri Özgen")
print("Danışman: Mahir Atmış")
print("Kurum: Çukurova Üniversitesi Kozan MYO")
print("\n" + "="*70)

def create_sample_data():
    """300 öğrencilik örnek veri oluşturur"""
    print("\n📊 Veri Oluşturuluyor...")
    np.random.seed(42)
    n_samples = 300
    
    data = {
        'vize_notu': np.random.randint(30, 100, n_samples),
        'odev_ortalamasi': np.random.randint(40, 100, n_samples),
        'devam_orani': np.random.randint(50, 100, n_samples),
        'odev_sayisi': np.random.randint(3, 12, n_samples),
        'calisma_saati': np.random.randint(2, 25, n_samples),
        'onceki_donem_ortalamasi': np.random.randint(40, 95, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    df['basari_skoru'] = (
        df['vize_notu'] * 0.30 +
        df['odev_ortalamasi'] * 0.25 +
        df['devam_orani'] * 0.20 +
        (df['odev_sayisi'] / 12 * 100) * 0.15 +
        (df['calisma_saati'] / 25 * 100) * 0.10
    )
    
    df['basarili'] = (df['basari_skoru'] >= 60).astype(int)
    
    print(f"✅ Toplam {len(df)} öğrenci verisi oluşturuldu")
    print(f"   Başarılı: {df['basarili'].sum()} öğrenci (%{df['basarili'].sum()/len(df)*100:.1f})")
    print(f"   Başarısız: {len(df) - df['basarili'].sum()} öğrenci (%{(len(df)-df['basarili'].sum())/len(df)*100:.1f})")
    
    return df

def preprocess_data(df):
    """Veriyi modele hazırlar"""
    print("\n🔧 Veri Ön İşleme Yapılıyor...")
    
    feature_columns = ['vize_notu', 'odev_ortalamasi', 'devam_orani', 
                       'odev_sayisi', 'calisma_saati', 'onceki_donem_ortalamasi']
    
    X = df[feature_columns]
    y = df['basarili']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✅ Eğitim seti: {len(X_train)} örnek (%80)")
    print(f"✅ Test seti: {len(X_test)} örnek (%20)")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_columns

def train_and_compare_models(X_train, X_test, y_train, y_test):
    """Farklı algoritmaları dener ve en iyisini seçer"""
    print("\n🤖 Modeller Eğitiliyor ve Karşılaştırılıyor...")
    print("="*70)
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(probability=True, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n📍 {name} eğitiliyor...")
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred
        }
        
        if y_pred_proba is not None:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            results[name]['roc_auc'] = roc_auc
        
        print(f"   ✅ Doğruluk (Accuracy): {accuracy:.4f} ({accuracy*100:.2f}%)")
        if y_pred_proba is not None:
            print(f"   ✅ ROC-AUC Skoru: {roc_auc:.4f}")
    
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_model = results[best_model_name]['model']
    
    print("\n" + "="*70)
    print(f"🏆 EN İYİ MODEL: {best_model_name}")
    print(f"   Doğruluk Oranı: {results[best_model_name]['accuracy']*100:.2f}%")
    print("="*70)
    
    return best_model, best_model_name, results

def save_model(model, scaler, feature_columns, model_name):
    """Modeli ve araçları kaydeder"""
    print("\n💾 Model Kaydediliyor...")
    
    joblib.dump(model, 'student_success_model.pkl')
    print("   ✅ student_success_model.pkl")
    
    joblib.dump(scaler, 'scaler.pkl')
    print("   ✅ scaler.pkl")
    
    model_info = {
        'model_name': model_name,
        'feature_columns': feature_columns,
        'version': '1.0',
        'description': 'Öğrenci Başarı Tahmin Modeli - TÜBİTAK 2209-A'
    }
    
    with open('model_info.json', 'w', encoding='utf-8') as f:
        json.dump(model_info, f, ensure_ascii=False, indent=4)
    print("   ✅ model_info.json")

def test_prediction(model, scaler, feature_columns):
    """Örnek tahmin yapar"""
    print("\n" + "="*70)
    print("🧪 ÖRNEK TAHMİN TESTİ")
    print("="*70)
    
    sample_student = {
        'vize_notu': 75,
        'odev_ortalamasi': 80,
        'devam_orani': 85,
        'odev_sayisi': 9,
        'calisma_saati': 12,
        'onceki_donem_ortalamasi': 70
    }
    
    print("\nÖrnek Öğrenci:")
    for key, value in sample_student.items():
        print(f"   {key}: {value}")
    
    input_data = pd.DataFrame([sample_student])[feature_columns]
    input_scaled = scaler.transform(input_data)
    
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]
    
    print(f"\nTahmin Sonucu:")
    print(f"   Başarı Durumu: {'✅ Başarılı' if prediction == 1 else '❌ Başarısız'}")
    print(f"   Başarılı Olma Olasılığı: %{prediction_proba[1]*100:.2f}")
    print(f"   Başarısız Olma Olasılığı: %{prediction_proba[0]*100:.2f}")

def main():
    df = create_sample_data()
    X_train, X_test, y_train, y_test, scaler, feature_columns = preprocess_data(df)
    best_model, best_model_name, results = train_and_compare_models(X_train, X_test, y_train, y_test)
    save_model(best_model, scaler, feature_columns, best_model_name)
    test_prediction(best_model, scaler, feature_columns)
    
    print("\n" + "="*70)
    print("✅ EĞİTİM TAMAMLANDI!")
    print("="*70)
    print("\nOluşturulan Dosyalar:")
    print("   1. student_success_model.pkl (Eğitilmiş model)")
    print("   2. scaler.pkl (Veri normalizasyon aracı)")
    print("   3. model_info.json (Model bilgileri)")
    print("\nBu dosyaları Flask API ile kullanabilirsiniz.")
    print("Sunucuyu başlatmak için: python app.py")
    print("="*70)

if __name__ == "__main__":
    main()