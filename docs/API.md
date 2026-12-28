# Cyberlytics API Reference

Local API documentation: http://127.0.0.1:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/admin/users` | Create User |
| POST | `/api/v1/analytics/correlate` | Correlate |
| POST | `/api/v1/anomaly/predict` | Anomaly |
| POST | `/api/v1/assistant` | Assistant |
| GET | `/api/v1/auth/me` | Me |
| POST | `/api/v1/auth/token` | Login |
| GET | `/api/v1/explanations/{model_id}` | Explanation |
| GET | `/api/v1/graph/neighborhood` | Neighborhood |
| GET | `/api/v1/graph/search` | Graph Search |
| GET | `/api/v1/graph/summary` | Graph Summary |
| GET | `/api/v1/intelligence/feeds` | Feed Status |
| POST | `/api/v1/intelligence/search` | Semantic Search |
| GET | `/api/v1/intelligence/statistics` | Statistics |
| GET | `/api/v1/mitre/techniques` | Techniques |
| GET | `/api/v1/models` | List Models |
| GET | `/api/v1/models/performance` | Performance |
| POST | `/api/v1/predict/{model_id}` | Predict |
| GET | `/api/v1/reports` | Reports |
| GET | `/api/v1/vulnerabilities` | Vulnerabilities |
| GET | `/api/v1/vulnerabilities/{cve_id}` | Vulnerability |
| GET | `/api/v1/vulnerabilities/{cve_id}/risk` | Risk |
| GET | `/health` | Health |
