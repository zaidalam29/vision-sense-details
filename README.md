# Vision Sense — Interview Answer (5–7 Minutes)

Currently, I'm working on an AI-based video analytics platform called **Vision Sense**. It is an enterprise surveillance solution that processes live CCTV camera streams in real time and detects different events like vehicle number plates, vehicle types, fire, smoking, PPE violations, and other custom objects requested by clients.

The objective of this project is to automatically monitor industrial premises and immediately notify the responsible people whenever a critical event is detected.

---

## Overall Architecture

```
                 CCTV Camera
                      │
              RTSP Live Stream
                      │
         Stream Processing Service
                      │
      Extract Frames (Every N milliseconds)
                      │
                      ▼
            AI Detection Service
        (YOLOv8 / YOLOv11 / YOLO26)
                      │
          Object Detection + Confidence
                      │
         ┌────────────┴─────────────┐
         │                          │
   Vehicle Detection          Fire/Smoking/PPE
         │                          │
         └────────────┬─────────────┘
                      │
              Business Validation
                      │
           Save Image into AWS S3
                      │
           Store Metadata in PostgreSQL
                      │
          Publish Event to Kafka Topic
                      │
         Notification Microservice
                      │
               Firebase Cloud Messaging
                      │
                  Mobile App
                      │
          Manager / Security / Caretaker

                React Admin Panel
                      │
                FastAPI REST APIs
                      │
                 PostgreSQL Database
```

---

## Component-by-Component Explanation

### 1. Camera Stream

The process starts with CCTV cameras installed at different client locations. Cameras expose an RTSP stream, and our backend continuously reads these streams.

**Interviewer:** Why RTSP?

**Answer:** RTSP is the standard protocol used by IP cameras for real-time video streaming. It provides low latency and continuous frame delivery.

---

### 2. Frame Extraction

Instead of processing every frame, we extract frames at configurable intervals, for example every 200–500 milliseconds.

**Why?**
- Processing every frame wastes GPU
- Increases latency
- Increases infrastructure cost

We only process enough frames to detect important events.

**Interviewer:** Why not every frame?

**Answer:** A camera can produce 30 FPS. If we process every frame from hundreds of cameras, GPU utilization becomes extremely high. Processing selected frames gives almost the same detection accuracy while significantly reducing compute cost.

---

### 3. AI Detection

**Interviewer:** How do you detect?

**Answer:** Each extracted frame is sent to our AI inference service. We use YOLO models because they provide high-speed real-time object detection with good accuracy.

**Flow:**
```
Frame → YOLO → Bounding Boxes → Confidence Score → Detected Object
```

**Example:**
| Object   | Confidence |
|----------|-----------|
| Fire     | 97% |
| Helmet   | 95% |
| Truck    | 98% |
| Smoking  | 92% |

**Interviewer:** Why YOLO?

**Answer:** YOLO performs object detection in a single forward pass, making it much faster than traditional two-stage detectors like Faster R-CNN. Since our application requires real-time inference, YOLO is the better choice.

---

### 4. Confidence Threshold

**Interviewer:** What if confidence is low?

**Answer:** We configure confidence thresholds. For example, if fire confidence is below 80%, we ignore the prediction to reduce false positives.

---

### 5. Vehicle Detection

If a vehicle is detected:

```
Vehicle → Crop Image → Number Plate OCR → Vehicle Type → Store Record
```

**Vehicle Types:** Truck, Bus, Bike, Car, etc.

---

### 6. Save Image

**Interviewer:** Why AWS S3?

**Answer:** Images are binary files, and storing them inside PostgreSQL would increase database size and reduce query performance. Therefore we store images in S3 and only save the image URL in PostgreSQL.

> Very good production answer.

---

### 7. Database

Store only metadata:

- Detection ID
- Camera ID
- Object
- Confidence
- Image URL
- Timestamp
- Status
- Location
- User

---

### 8. Kafka

**Interviewer:** Why Kafka?

**Best Answer:** Notification sending should not block the AI pipeline. If we directly call Firebase after detection, detection latency increases. Kafka decouples detection from notification, allowing both services to scale independently.

**Architecture:**
```
Detection → Kafka Producer → Kafka Topic → Notification Service → FCM
```

---

### 9. FCM (Firebase Cloud Messaging)

**Interviewer:** Why Firebase?

**Answer:** Firebase Cloud Messaging provides reliable push notifications for Android and iOS devices. It supports device tokens, retry mechanisms, and high scalability.

---

### 10. Role-Based Notification

**Fire event:**
```
Fire → Plant Manager → Security → Safety Officer
```

**Vehicle event:**
```
Vehicle → Gate Security → Warehouse Manager
```

Each role receives different notifications.

---

### 11. React Admin Panel

- Live Cameras
- Detection History
- Image Gallery
- Analytics
- User Management
- Camera Management
- Reports
- Notification Logs

---

### 12. FastAPI

**Interviewer:** Why FastAPI?

**Answer:** FastAPI provides asynchronous request handling, automatic OpenAPI documentation, high performance, and works well with Python AI libraries.

**Interviewer:** Why not Flask?

**Answer:** Flask is synchronous by default and requires additional setup for async workloads. FastAPI is better suited for high-concurrency AI services.

---

### 13. Handling Millions of Requests

This is the favourite question.

**Don't say:** "We increase server RAM." — Wrong.

**Say:**
```
Internet
   │
Load Balancer
   │
FastAPI Instance 1 / 2 / 3 / N
   │
Kafka
   │
Worker Services
   │
Database
```

**Explanation:** FastAPI is stateless, so we deploy multiple instances behind a load balancer. Incoming requests are distributed across instances. Long-running tasks like AI inference, notifications, and image processing are handled asynchronously through Kafka consumers. This allows horizontal scaling based on traffic.

**Interviewer:** How many FastAPI instances?

**Answer:** We don't keep a fixed number. In production, instances scale horizontally based on CPU, memory, GPU utilization, or request rate using container orchestration.

---

## Docker

```
Frontend Container
   │
Backend Container
   │
AI Service Container
   │
Kafka Container
   │
Redis
   │
PostgreSQL
   │
Nginx
```

### Nginx

**Interviewer:** Why Nginx?

**Answer:** Nginx works as a reverse proxy and load balancer. It distributes incoming traffic across FastAPI instances, handles SSL termination, serves static assets, and improves performance.

### Redis

**Interviewer:** Where will you use Redis?

- Cache camera configuration
- Cache frequently accessed metadata
- Store short-lived sessions or tokens
- Reduce repeated database queries

---

## Security

- JWT Authentication
- Role Based Access
- HTTPS
- API Gateway
- Signed S3 URLs
- Encrypted Secrets / Environment Variables

---

## Monitoring

- Prometheus
- Grafana
- CloudWatch
- Application Logs
- Kafka Monitoring
- GPU Utilization
- Request Latency

---

## Deployment

```
Developer
   │
Git Push
   │
GitHub
   │
CI/CD Pipeline
   │
Docker Build
   │
Docker Registry
   │
Kubernetes
   │
Rolling Update
   │
Production
```

---

## Cross Questions

**Q: Why Kafka instead of RabbitMQ?**
Kafka is designed for high-throughput event streaming, durable message storage, replay capability, and handling millions of events. RabbitMQ is excellent for traditional task queues, but Kafka is more suitable for large-scale streaming pipelines like ours.

**Q: What if Kafka goes down?**
We configure replication across brokers, use acknowledgements (`acks=all`), monitor consumer lag, and persist events. If a broker fails, another replica becomes the leader, minimizing downtime.

**Q: What if S3 is down?**
The detection service should continue processing. Failed uploads are retried asynchronously, and failed events are placed in a retry or dead-letter queue so they can be processed later without blocking real-time detection.

**Q: How do you reduce latency?**
- Process selected frames instead of every frame
- Run inference on GPUs
- Use asynchronous FastAPI endpoints
- Publish events to Kafka instead of making synchronous notification calls
- Scale services horizontally behind a load balancer
- Cache frequently accessed configuration

**Q: How do you improve AI accuracy?**
We collect production images, annotate them, retrain YOLO on client-specific datasets, tune confidence thresholds, and continuously evaluate precision, recall, and mAP before deploying updated models.

**Q: What is the complete request flow?**
The camera continuously streams video over RTSP. A stream processing service extracts frames at configurable intervals and sends them to the YOLO inference service. YOLO detects objects and returns bounding boxes with confidence scores. If an event meets the configured threshold, the image is uploaded to Amazon S3, metadata is stored in PostgreSQL, and an event is published to Kafka. A notification microservice consumes the event and sends push notifications through Firebase Cloud Messaging to users based on their roles. Meanwhile, the React admin panel calls FastAPI APIs to display live detections, history, reports, and analytics.
