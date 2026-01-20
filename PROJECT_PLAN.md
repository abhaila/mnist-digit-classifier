# MNIST Digit Classifier - Project Plan

## Project Overview

Build, containerize, and deploy a web application that allows users to draw handwritten digits and get real-time predictions from a PyTorch-trained machine learning model.

**Live Example**: https://mnist-example.ml.institute

---

## Project Requirements

### 1. Train a PyTorch Model
- Develop a basic PyTorch model to classify handwritten digits from the MNIST dataset
- Train it locally and confirm reasonable accuracy (target: >95%)
- Save trained model weights for deployment

### 2. Interactive Front-End
- Create a web interface using Streamlit
- Canvas/drawing area for users to draw digits
- Display prediction results:
  - **Predicted digit** (0-9)
  - **Confidence score** (probability)
  - **True label input** (user feedback)

### 3. Logging with PostgreSQL
- Log every prediction to database with:
  - Timestamp
  - Predicted digit
  - Confidence score
  - User-provided true label

### 4. Containerization with Docker
- Containerize all components:
  - PyTorch model/service
  - Streamlit web app
  - PostgreSQL database
- Use Docker Compose for multi-container orchestration

### 5. Deployment
- Deploy to self-managed server (e.g., Hetzner)
- Make accessible via public IP or domain
- Configure firewall and security settings

---

## Proposed Project Structure

```
mnist-digit-classifier/
├── model/
│   ├── train.py              # Training script
│   ├── model.py              # Model architecture
│   └── model.pth             # Saved model weights
├── app/
│   ├── app.py                # Streamlit application
│   ├── requirements.txt      # Python dependencies
│   └── Dockerfile            # Container definition
├── database/
│   └── init.sql              # Database initialization script
├── docker-compose.yml        # Multi-container orchestration
├── .env                      # Environment variables
├── .gitignore
└── README.md
```

---

## Implementation Plan

### Phase 1: Project Setup
**Goal**: Create project structure and development environment

- [x] Create project directory structure
- [ ] Initialize git repository
- [ ] Create virtual environment
- [ ] Install core dependencies (PyTorch, Streamlit, psycopg2)

---

### Phase 2: Model Development
**Goal**: Train and save a working MNIST classifier

#### Tasks:
1. **Create model architecture** (`model/model.py`)
   - Simple CNN with 2-3 convolutional layers
   - Fully connected layers for classification
   - Output: 10 classes (digits 0-9)

2. **Write training script** (`model/train.py`)
   - Load MNIST dataset using torchvision
   - Implement training loop
   - Add validation during training
   - Save best model weights

3. **Train and validate**
   - Train for 10-15 epochs
   - Target accuracy: >95% on validation set
   - Save final model as `model.pth`

**Expected Output**: Trained model file with good accuracy

---

### Phase 3: Web Interface Development
**Goal**: Build interactive Streamlit app for digit recognition

#### Tasks:
1. **Set up Streamlit app** (`app/app.py`)
   - Create basic layout and title
   - Load trained PyTorch model at startup

2. **Integrate drawing canvas**
   - Install `streamlit-drawable-canvas` component
   - Configure canvas size (280x280 pixels, scaled to 28x28 for model)
   - Add clear/reset button

3. **Implement prediction logic**
   - Preprocess canvas image:
     - Convert to grayscale
     - Resize to 28x28
     - Normalize pixel values
     - Convert to PyTorch tensor
   - Run inference
   - Display prediction and confidence

4. **Add user feedback UI**
   - Input field for true label
   - Submit button to log data
   - Display previous predictions (optional)

**Expected Output**: Working web app that can classify drawn digits

---

### Phase 4: Database Integration
**Goal**: Set up PostgreSQL and log all predictions

#### Tasks:
1. **Design database schema** (`database/init.sql`)
   ```sql
   CREATE TABLE predictions (
       id SERIAL PRIMARY KEY,
       timestamp TIMESTAMP DEFAULT NOW(),
       predicted_digit INTEGER NOT NULL,
       confidence FLOAT NOT NULL,
       true_label INTEGER,
       image_data BYTEA  -- optional: store the drawing
   );
   ```

2. **Implement database connection**
   - Use `psycopg2` or `SQLAlchemy`
   - Create connection pool
   - Handle connection errors gracefully

3. **Add logging functionality**
   - Insert prediction data after each inference
   - Include user-provided true label when submitted
   - Optional: Store image data as binary

4. **Test database operations**
   - Verify data is being logged correctly
   - Check timestamp accuracy
   - Test connection recovery

**Expected Output**: All predictions logged to PostgreSQL database

---

### Phase 5: Containerization
**Goal**: Package application in Docker containers

#### Tasks:
1. **Create Streamlit Dockerfile** (`app/Dockerfile`)
   ```dockerfile
   FROM python:3.9-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install -r requirements.txt
   COPY . .
   EXPOSE 8501
   CMD ["streamlit", "run", "app.py"]
   ```

2. **Create docker-compose.yml**
   - Define services:
     - `app`: Streamlit application (port 8501)
     - `db`: PostgreSQL (port 5432)
   - Configure environment variables
   - Set up volumes for database persistence
   - Define network for inter-container communication

3. **Add environment configuration**
   - Create `.env` file for secrets
   - Database credentials
   - Model path
   - Any API keys (if needed)

4. **Test locally**
   - Build containers: `docker-compose build`
   - Run containers: `docker-compose up`
   - Verify all services start correctly
   - Test full workflow end-to-end

**Expected Output**: Working multi-container application running locally

---

### Phase 6: Deployment
**Goal**: Deploy application to production server

#### Tasks:
1. **Set up server**
   - Provision server (Hetzner Cloud, DigitalOcean, AWS EC2)
   - Install Docker and Docker Compose
   - Configure firewall rules
     - Allow port 8501 (or 80/443 with reverse proxy)
     - Block direct PostgreSQL access from public

2. **Transfer application files**
   - Option A: Use git (push to GitHub, pull on server)
   - Option B: Use SCP to copy files
   - Ensure model weights are included

3. **Configure production environment**
   - Set production environment variables
   - Configure persistent volumes for database
   - Set up automatic restart policies

4. **Deploy and test**
   - Run `docker-compose up -d` on server
   - Test application via public IP
   - Verify database logging works
   - Check container health and logs

5. **Optional: Domain and SSL**
   - Point domain to server IP
   - Set up Nginx reverse proxy
   - Configure SSL with Let's Encrypt
   - Update firewall for HTTPS (port 443)

**Expected Output**: Application accessible via public URL

---

## Technical Considerations

### Model Inference
- Load model once at application startup (not per request)
- Use `model.eval()` mode for inference
- Consider CPU vs GPU deployment

### Image Preprocessing
- Canvas output → grayscale → 28x28 resize → normalize → tensor
- Match preprocessing to training data exactly
- Handle edge cases (empty canvas, very light drawings)

### Database Connection
- Use connection pooling for efficiency
- Handle connection failures gracefully
- Implement reconnection logic

### Security
- Don't expose PostgreSQL port publicly
- Use environment variables for credentials
- Consider rate limiting for API requests
- Sanitize user inputs (true label validation)

### Performance
- Model inference should be <100ms
- Use lightweight model architecture
- Consider caching if needed

### Persistence
- Use Docker volumes for database data
- Backup strategy for production data
- Model versioning (track which model is deployed)

---

## Testing Checklist

### Local Development
- [ ] Model accuracy >95% on MNIST test set
- [ ] Canvas drawing produces correct 28x28 input
- [ ] Predictions display with correct confidence scores
- [ ] Database logs entries successfully
- [ ] Docker containers build without errors
- [ ] Docker Compose orchestrates all services correctly

### Deployment
- [ ] Application accessible from public IP/domain
- [ ] All features work on deployed version
- [ ] Database persists data across restarts
- [ ] Logs are accessible for debugging
- [ ] Application handles errors gracefully

---

## Key Technologies

- **Machine Learning**: PyTorch, torchvision
- **Web Framework**: Streamlit
- **Database**: PostgreSQL
- **Containerization**: Docker, Docker Compose
- **Deployment**: Linux server (Ubuntu/Debian), Nginx (optional)
- **Additional Libraries**:
  - `streamlit-drawable-canvas` for drawing interface
  - `psycopg2` or `SQLAlchemy` for database
  - `Pillow` for image processing
  - `numpy` for array operations

---

## Estimated Timeline

1. **Phase 1-2** (Model Training): 2-3 hours
2. **Phase 3** (Web Interface): 3-4 hours
3. **Phase 4** (Database): 2-3 hours
4. **Phase 5** (Containerization): 2-3 hours
5. **Phase 6** (Deployment): 2-4 hours

**Total**: 11-17 hours for complete implementation

---

## Resources

- MNIST Dataset: Available via `torchvision.datasets.MNIST`
- Streamlit Documentation: https://docs.streamlit.io
- Streamlit Drawable Canvas: https://github.com/andfanilo/streamlit-drawable-canvas
- PyTorch Tutorials: https://pytorch.org/tutorials
- Docker Documentation: https://docs.docker.com

---

## Success Criteria

✓ Model achieves >95% accuracy on test set
✓ Users can draw digits and receive predictions
✓ Predictions include digit and confidence score
✓ Users can provide feedback (true label)
✓ All predictions logged to PostgreSQL
✓ Application runs in Docker containers
✓ Application deployed and publicly accessible
✓ System is stable and handles errors gracefully
