# Deployment Guide - RecycleVision

## 📤 Deployment Options

This guide covers multiple ways to deploy the RecycleVision application.

---

## Option 1: Local Deployment (Recommended for Testing)

### Prerequisites
- Python 3.8+
- 4GB RAM minimum
- 2GB disk space

### Steps

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Prepare Dataset**
```bash
python main.py
```

3. **Run Streamlit App**
```bash
streamlit run streamlit_app.py
```

4. **Access Application**
- Open browser to `http://localhost:8501`

---

## Option 2: Streamlit Cloud Deployment (Easiest)

### Prerequisites
- GitHub account
- Streamlit Cloud account (free)

### Steps

1. **Push to GitHub**
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin <your-repo-url>
git push -u origin main
```

2. **Deploy on Streamlit Cloud**
- Go to https://streamlit.io/cloud
- Click "New app"
- Select your GitHub repository
- Choose `streamlit_app.py`
- Click "Deploy"

3. **Configure App Secrets (if needed)**
- In Streamlit Cloud dashboard
- Click "Advanced settings"
- Add any required environment variables

### Benefits
✅ Free hosting
✅ Automatic updates from GitHub
✅ Custom domain support
✅ Scaling included

---

## Option 3: Docker Deployment

### Create Dockerfile

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Create necessary directories
RUN mkdir -p data/raw data/processed models results

# Expose port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Run Streamlit
CMD ["streamlit", "run", "streamlit_app.py"]
```

### Steps

1. **Build Docker Image**
```bash
docker build -t recyclev ision:latest .
```

2. **Run Docker Container**
```bash
docker run -p 8501:8501 recyclev ision:latest
```

3. **Access Application**
- Open browser to `http://localhost:8501`

---

## Option 4: AWS EC2 Deployment

### Prerequisites
- AWS account
- SSH key pair
- Basic AWS knowledge

### Steps

1. **Launch EC2 Instance**
- Instance type: t3.medium (or larger)
- OS: Ubuntu 20.04 LTS
- Storage: 20GB minimum
- Security group: Allow port 8501

2. **SSH into Instance**
```bash
ssh -i your-key.pem ec2-user@your-instance-ip
```

3. **Install Dependencies**
```bash
sudo apt update
sudo apt install python3-pip python3-venv git

# Install FFmpeg (for video processing if needed)
sudo apt install ffmpeg
```

4. **Clone Repository**
```bash
git clone <your-repo-url>
cd Garbage_Image_Classification_Using_DL
```

5. **Create Virtual Environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

6. **Install Python Dependencies**
```bash
pip install -r requirements.txt
```

7. **Run Streamlit with Gunicorn**
```bash
streamlit run streamlit_app.py --server.port=8501 &
```

8. **Set Up Nginx Reverse Proxy**
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
    }
}
```

---

## Option 5: Google Cloud Platform (GCP) Deployment

### Prerequisites
- Google Cloud account
- gcloud CLI installed

### Steps

1. **Create GCP Project**
```bash
gcloud projects create recyclev ision-app
gcloud config set project recyclev ision-app
```

2. **Enable Required APIs**
```bash
gcloud services enable run.googleapis.com
gcloud services enable storage-api.googleapis.com
```

3. **Prepare for Cloud Run**

Create `app.yaml`:
```yaml
runtime: python39
entrypoint: streamlit run streamlit_app.py --server.port=8080
env: standard
```

4. **Deploy to Cloud Run**
```bash
gcloud run deploy recyclev ision --source .
```

---

## Option 6: Heroku Deployment

### Prerequisites
- Heroku account
- Heroku CLI installed

### Steps

1. **Create Procfile**
```
web: streamlit run streamlit_app.py --server.port=$PORT
```

2. **Create setup.sh**
```bash
mkdir -p ~/.streamlit/
echo "[client]
headless = true
port = $PORT
enableCORS = false
" > ~/.streamlit/config.toml
```

3. **Initialize Heroku App**
```bash
heroku create your-app-name
```

4. **Deploy**
```bash
git push heroku main
```

5. **View Logs**
```bash
heroku logs --tail
```

---

## Option 7: Azure App Service Deployment

### Prerequisites
- Azure account
- Azure CLI installed

### Steps

1. **Create Resource Group**
```bash
az group create --name recyclev ision-rg --location eastus
```

2. **Create App Service Plan**
```bash
az appservice plan create --name recyclev ision-plan \
  --resource-group recyclev ision-rg --sku B1 --is-linux
```

3. **Create Web App**
```bash
az webapp create --resource-group recyclev ision-rg \
  --plan recyclev ision-plan --name recyclev ision-app
```

4. **Deploy from GitHub**
```bash
az webapp deployment source config --resource-group recyclev ision-rg \
  --name recyclev ision-app --repo-url <github-url> --branch main --manual-integration
```

---

## Performance Optimization for Production

### 1. Load Balancing
```python
# Implement caching for models
import streamlit as st

@st.cache_resource
def load_model(model_path):
    from tensorflow.keras.models import load_model
    return load_model(model_path)
```

### 2. Database Integration (Optional)
```python
# Add PostgreSQL for user predictions
import psycopg2
conn = psycopg2.connect("dbname=recyclev ision user=postgres")
```

### 3. Monitoring and Logging
```python
import logging
logging.basicConfig(
    filename='app.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
```

### 4. Rate Limiting
```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
```

---

## Scaling Considerations

### For High Traffic
- Use CDN (CloudFront, Cloudflare)
- Implement caching layer (Redis)
- Use load balancer
- Scale horizontally with multiple instances

### Model Optimization
- Quantize models for faster inference
- Use ONNX for cross-platform compatibility
- Implement model serving (TensorFlow Serving, Seldon)

### Database
- Use managed databases
- Implement connection pooling
- Regular backups

---

## Security Best Practices

### API Security
```python
# Add authentication
import streamlit as st
if not st.session_state.get('authenticated'):
    st.stop()
```

### Environment Variables
```bash
# Store in .env file
KAGGLE_USERNAME=xxx
KAGGLE_KEY=xxx
DATABASE_URL=xxx
```

### SSL/HTTPS
```nginx
# Nginx SSL configuration
ssl_certificate /etc/ssl/certs/your-cert.crt;
ssl_certificate_key /etc/ssl/private/your-key.key;
```

---

## Monitoring & Maintenance

### Health Checks
```python
@app.route('/health')
def health():
    return {'status': 'healthy'}, 200
```

### Logging
- Use CloudWatch (AWS), Cloud Logging (GCP), or Application Insights (Azure)
- Monitor error rates and performance metrics

### Updates
- Regular model retraining
- Dependency updates
- Security patches

---

## Cost Estimation (Monthly)

| Option | Cost | Pros | Cons |
|--------|------|------|------|
| Streamlit Cloud | Free | Easy, automatic updates | Limited customization |
| AWS EC2 | $10-50 | Scalable, flexible | Requires management |
| Heroku | $7-50 | Simple, easy scaling | Limited free tier |
| Google Cloud | $5-30 | Good performance | Complexity |
| Azure | $10-50 | Enterprise support | Higher cost |
| Docker | $5-20 | Portable, efficient | Setup required |

---

## Troubleshooting Deployment Issues

### Port Already in Use
```bash
# Linux/Mac
lsof -i :8501
kill -9 <PID>

# Windows
Get-NetTCPConnection -LocalPort 8501
Stop-Process -Id <PID>
```

### Model Loading Issues
```python
# Check model path
import os
print(os.path.exists('models/model.h5'))
```

### Memory Issues
```bash
# Monitor memory usage
watch -n 1 "free -h"
top
```

### Network Connectivity
```bash
# Test connection
curl https://your-deployed-app.com/health
```

---

## Maintenance Checklist

- [ ] Weekly: Monitor server logs
- [ ] Monthly: Update dependencies
- [ ] Monthly: Review performance metrics
- [ ] Quarterly: Retrain models with new data
- [ ] Quarterly: Security audit
- [ ] Annually: Full system review

---

## Support & Documentation

- Streamlit Docs: https://docs.streamlit.io
- TensorFlow Serving: https://www.tensorflow.org/tfx/guide/serving
- Docker Docs: https://docs.docker.com
- AWS Documentation: https://docs.aws.amazon.com

---

**Last Updated**: 2024  
**Version**: 1.0
