# Beginner's Guide to Deploying ResearchMind on Google Cloud Platform (GCP)

This guide is written for someone who is **new to Google Cloud Platform**. It explains what each GCP service does, **why** we do each step, how to configure GCP once through the **Google Cloud Console**, and how to **deploy directly from GitHub** via GitHub Actions.

*(If you ever prefer running commands instead of clicking through the GCP Console, an optional **`gcloud` Console Terminal** section is included at the bottom.)*

---

## 1. The Big Picture (How Deployment Works)

Instead of renting and maintaining a server 24/7, we package this app as a Docker container and deploy it to **Google Cloud Run** directly from **GitHub Actions**.

Every time you push to `main` (or click **Run workflow** in GitHub), GitHub automatically tests the code, submits the `Dockerfile` to **Google Cloud Build** to build and push the container image to **Artifact Registry**, and deploys your live HTTPS app to **Cloud Run**:

```mermaid
flowchart LR
    DEV["GitHub Repository (main branch)"] -->|"Triggers workflow"| GHA["GitHub Actions (deploy.yml)"]
    GHA -->|"1. Short-lived OIDC token"| WIF["Workload Identity Federation"]
    WIF -->|"2. Temporary GCP access"| CB["Google Cloud Build"]
    GHA -->|"3. Submit source + Dockerfile"| CB
    CB -->|"4. Build & push image"| AR["Artifact Registry (Docker Images)"]
    GHA -->|"5. Deploy Cloud Run service"| CR["Google Cloud Run (Live HTTPS App)"]
    AR -->|"Pulls image"| CR
    SM["Secret Manager (GROQ_API_KEY)"] -->|"6. Injected securely at runtime"| CR
    USER["User Browser (HTTPS)"] <--> CR
```

---

## 2. GCP Services Explained (What Each One Does & Why We Use It)

| Service / Concept | What It Is | Why We Use It |
|---|---|---|
| **GCP Project** | A top-level container holding all cloud resources, permissions, and billing for an app. | Keeps this app completely isolated from any other projects in the GCP account. |
| **Cloud Billing** | Links a billing account to a GCP Project. | Cloud Run and Secret Manager offer free tiers, **but GCP requires an active billing account** before Cloud Run can be enabled. |
| **GCP APIs** | Individual cloud services (disabled by default in every new project). | Turning on only the APIs we actually use keeps the project secure and avoids accidental usage of other paid services. |
| **Cloud Build** | Managed serverless CI build service in Google Cloud. | Builds the `Dockerfile` (CPU PyTorch + BGE model cache) inside GCP and pushes the resulting image directly to Artifact Registry (includes 120 free build-minutes/day on default machines). |
| **Artifact Registry** | Private storage in GCP for Docker container images. | Cloud Run runs images stored here. Adding a cleanup policy removes old builds so storage costs stay minimal. |
| **Cloud Run** | Serverless container platform that runs Docker images over HTTPS automatically. | Gives you an HTTPS URL automatically, manages SSL certificates, and **scales to 0 instances when idle** (zero compute cost when nobody is using it). |
| **Secret Manager** | Encrypted vault for sensitive credentials like `GROQ_API_KEY`. | Keeps API keys out of GitHub commits, Docker images, and plaintext environment variables. |
| **Service Accounts (IAM)** | Non-human identities used by software (like Cloud Run or GitHub Actions). | Enforces **least privilege**: the running app can *only* read its Groq secret, while GitHub Actions can *only* push images and deploy Cloud Run. |
| **Workload Identity Federation (WIF)** | A keyless OIDC trust bridge between GitHub Actions and GCP. | Avoids downloading long-lived Service Account JSON keys (which are risky if leaked). GitHub receives short-lived credentials valid only for that workflow run. |

---

## 3. Prerequisites

Before starting, make sure you have:

1. **A Google Cloud Account** with access to [console.cloud.google.com](https://console.cloud.google.com/) and an active Billing Account.
2. **A GitHub Repository** containing this project code (including `.github/workflows/deploy.yml` and `Dockerfile`).
3. **A Groq API Key** from [console.groq.com/keys](https://console.groq.com/keys).

---

## 4. Step-by-Step Setup (Google Cloud Console + GitHub)

### Step 1: Create a GCP Project & Verify Billing

1. Open the [Google Cloud Console](https://console.cloud.google.com/).
2. Click the **Project dropdown** in the top navigation bar and click **New Project**.
3. Enter a project name (for example, `research-assistant`), note the generated **Project ID** (for example, `research-assistant-412309`), and click **Create**.
4. Make sure the new project is selected in the top dropdown.
5. Open the left menu (**☰**) -> **Billing** and ensure this project is linked to an active Billing Account.

**Why we do this:** Every GCP resource lives inside a project, and Google Cloud blocks enabling Cloud Run and Artifact Registry until a billing account is linked.

---

### Step 2: Enable the Required Google Cloud APIs

In the GCP Console top search bar, search for and **Enable** each of the following 7 APIs (click **APIs & Services -> Library**, search the API name, and click **Enable**):

1. **Cloud Run Admin API** (`run.googleapis.com`) — lets GitHub Actions deploy and manage your Cloud Run web service.
2. **Cloud Build API** (`cloudbuild.googleapis.com`) — lets Google Cloud Build compile your `Dockerfile` remotely in GCP.
3. **Artifact Registry API** (`artifactregistry.googleapis.com`) — lets you store Docker container images in GCP.
4. **Secret Manager API** (`secretmanager.googleapis.com`) — lets you store `GROQ_API_KEY` securely and pass it to Cloud Run.
5. **Identity and Access Management (IAM) API** (`iam.googleapis.com`) — lets you create Service Accounts and assign permissions.
6. **IAM Service Account Credentials API** (`iamcredentials.googleapis.com`) — lets GitHub Actions impersonate the deployer service account during CI/CD.
7. **Security Token Service API** (`sts.googleapis.com`) — exchanges GitHub's OIDC identity token for a temporary Google Cloud access token.

**Why we do this:** GCP keeps all APIs turned off by default so new projects start with minimal attack surface and zero surprise services enabled.

---

### Step 3: Create an Artifact Registry Docker Repository

1. In the GCP Console top search bar, search **Artifact Registry** and open it.
2. Click **+ Create Repository**.
3. Fill in:
   - **Name:** `research-assistant`
   - **Format:** `Docker`
   - **Mode:** `Standard`
   - **Location type:** `Region` -> pick a region close to your users (e.g., `us-central1` or `asia-south1`).
4. Expand **Cleanup policies** (recommended):
   - Add a **Keep** policy for the **5 most recent versions**.
   - Add a **Delete** policy for **untagged images older than 14 days**.
5. Click **Create**.

**Why we do this:** GitHub Actions pushes a fresh Docker image on every deployment to `main`. Artifact Registry stores those images in the same region as Cloud Run for fast startup, and the cleanup policy keeps image storage from growing forever.

---

### Step 4: Store `GROQ_API_KEY` in Secret Manager & Create the Runtime Service Account

#### 4A. Create the secret
1. Search **Secret Manager** in the GCP Console top search bar.
2. Click **+ Create Secret**.
3. Set **Name** to `groq-api-key`.
4. Paste your Groq API key (`gsk_...`) into **Secret value**.
5. Leave defaults for replication/rotation and click **Create secret**.

#### 4B. Create a least-privilege Runtime Service Account
1. Search **Service Accounts** (under **IAM & Admin**) in the top search bar.
2. Click **+ Create Service Account**.
3. Set **Service account name** to `sa-research-runtime` and click **Create and Continue**.
4. Skip granting project-wide roles -> click **Done**.
5. Copy its email address (it looks like `sa-research-runtime@<PROJECT_ID>.iam.gserviceaccount.com`).

#### 4C. Allow only the Runtime Service Account to read `groq-api-key`
1. Go back to **Secret Manager** and click `groq-api-key`.
2. Open the **Permissions** tab -> click **Grant Access**.
3. Under **New principals**, paste `sa-research-runtime@<PROJECT_ID>.iam.gserviceaccount.com`.
4. Under **Role**, select **Secret Manager Secret Accessor** (`roles/secretmanager.secretAccessor`).
5. Click **Save**.

**Why we do this:**
- Your `GROQ_API_KEY` is never committed to Git, baked into Docker, or stored as a plaintext variable in GitHub.
- Giving `sa-research-runtime` *only* read access to this single secret follows the **Principle of Least Privilege**.

---

### Step 5: Create the GitHub Actions Deployer Service Account

1. Go to **IAM & Admin -> Service Accounts** -> click **+ Create Service Account**.
2. Set **Service account name** to `sa-github-deployer` and click **Create and Continue**.
3. Under **Grant this service account access to project**, add these roles:
   - **Cloud Run Admin** (`roles/run.admin`)
   - **Artifact Registry Writer** (`roles/artifactregistry.writer`)
   - **Cloud Build Editor** (`roles/cloudbuild.builds.editor`)
   - **Cloud Build Service Account** (`roles/cloudbuild.builds.builder`)
   - **Storage Admin** (`roles/storage.admin`)
   - **Service Usage Consumer** (`roles/serviceusage.serviceUsageConsumer`)
   - **Service Account User** (`roles/iam.serviceAccountUser`)
4. Click **Done** and copy its email (`sa-github-deployer@<PROJECT_ID>.iam.gserviceaccount.com`).

**Why we do this:**
- We separate the **deployment identity** (`sa-github-deployer`) from the **running app identity** (`sa-research-runtime`).
- `Cloud Build Editor` + `Cloud Build Service Account` + `Storage Admin` + `Service Usage Consumer` let GitHub Actions submit `gcloud builds submit`, stage source code/logs in a regional GCS bucket, and execute the build using `sa-github-deployer`.
- `Artifact Registry Writer` lets Cloud Build push the built image and attach `:latest`, `Cloud Run Admin` deploys the Cloud Run service, and `Service Account User` permits both acting as `sa-github-deployer` during Cloud Build and attaching `sa-research-runtime` to Cloud Run.

---

### Step 6: Connect GitHub to GCP via Workload Identity Federation (Keyless Auth)

1. Go to **IAM & Admin -> Workload Identity Federation** in the GCP Console.
2. Click **Get Started** (or **+ Create Pool**).
3. **Create an identity pool:**
   - **Name:** `github-actions-pool`
   - Click **Continue**.
4. **Add a provider to pool:**
   - **Select a provider:** `OpenID Connect (OIDC)`
   - **Provider name:** `github-actions-provider`
   - **Issuer (URL):** `https://token.actions.githubusercontent.com`
   - **Audiences:** `Default audience`
   - Click **Continue**.
5. **Configure provider attributes:**
   - Map `google.subject` -> `assertion.sub`
   - Add mapping `attribute.actor` -> `assertion.actor`
   - Add mapping `attribute.repository` -> `assertion.repository`
   - Add mapping `attribute.ref` -> `assertion.ref`
   - Under **Attribute conditions**, enter:
     ```text
     assertion.repository == "your-github-username/your-repo-name"
     ```
     *(Replace with your exact GitHub `owner/repo` name.)*
   - Click **Save**.
6. **Grant GitHub access to impersonate `sa-github-deployer`:**
   - On the Workload Identity Pool page, click **Grant access**.
   - Choose **Grant access using service account impersonation**.
   - **Service account:** select `sa-github-deployer`.
   - **Select principals:** choose `repository` and enter `your-github-username/your-repo-name`.
   - Click **Save**.
7. On the **Providers** tab inside `github-actions-pool`, copy the full **Provider** resource name:
   ```text
   projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/github-actions-pool/providers/github-actions-provider
   ```

**Why we do this:**
- Traditional CI/CD tutorials download a private JSON key file and paste it into GitHub Secrets. If that key leaks, anyone has permanent access until rotated.
- Workload Identity Federation lets GitHub verify its identity via short-lived OIDC tokens, and the attribute condition guarantees **only your exact GitHub repository** can authenticate to your GCP project.

---

### Step 7: Configure GitHub Repository Variables & Secrets

1. Open your repository on **GitHub**.
2. Go to **Settings -> Secrets and variables -> Actions**.

#### 7A. Repository Variables (**Variables** tab -> **New repository variable**)

| Variable Name | Required | Example Value | Purpose |
|---|---|---|---|
| `GCP_PROJECT_ID` | **Yes** | `research-assistant-412309` | Target GCP Project ID |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | **Yes** | `projects/123.../providers/github-actions-provider` | WIF provider path copied in Step 6 |
| `GCP_SERVICE_ACCOUNT` | **Yes** | `sa-github-deployer@research-assistant-412309.iam.gserviceaccount.com` | Deployer SA email |
| `GCP_RUNTIME_SERVICE_ACCOUNT` | **Yes** (with Step 4) | `sa-research-runtime@research-assistant-412309.iam.gserviceaccount.com` | Runtime SA granted access to `groq-api-key` in Secret Manager |
| `GCP_REGION` | Optional (`us-central1`) | `us-central1` | Must match your Artifact Registry region |
| `GCP_REPOSITORY` | Optional (`research-assistant`) | `research-assistant` | Artifact Registry repo name from Step 3 |
| `GCP_SERVICE_NAME` | Optional (`research-assistant`) | `research-assistant` | Cloud Run service name |
| `GCP_GROQ_SECRET_NAME` | Optional (`groq-api-key`) | `groq-api-key` | Secret Manager secret name from Step 4 |
| `GCP_ALLOW_UNAUTHENTICATED` | Optional (`true`) | `true` | `true` for public URL, `false` for IAM login |

**Why Repository Variables instead of Secrets?**
These values are resource IDs and emails, not passwords. Because authentication uses Workload Identity Federation (no JSON key) and `GROQ_API_KEY` lives in GCP Secret Manager, no sensitive keys need to live in GitHub.

#### 7B. Repository Secrets (**Secrets** tab — only if needed)

- **Standard setup (GCP Secret Manager + WIF):** Leave **Secrets** empty (**0 GitHub Secrets required**). Cloud Run reads `groq-api-key` directly from GCP Secret Manager at runtime.
- **Fallback (if you skipped GCP Secret Manager in Step 4):** Add a single GitHub Secret named `GROQ_API_KEY` containing your `gsk_...` key, and do **not** set `GCP_GROQ_SECRET_NAME` in Variables. `.github/workflows/deploy.yml` automatically falls back to `secrets.GROQ_API_KEY`.

---

### Step 8: Deploy Directly from GitHub

1. Push your code to the `main` branch, **or** open your GitHub repository -> **Actions** -> **Deploy to Cloud Run** -> click **Run workflow**.
2. GitHub Actions automatically runs 4 stages defined in `.github/workflows/deploy.yml`:
   - **1. Test & Validate Config:** Checks required GitHub variables, runs `ruff check .`, and runs `pytest -v`.
   - **2. Build & Push Image (Cloud Build):** Submits the source and `Dockerfile` (filtered via `.dockerignore`) to **Google Cloud Build** (`gcloud builds submit`) in your target region, builds the container image (CPU-only PyTorch + pre-cached `BAAI/bge-small-en-v1.5`), and pushes both `:<commit-sha>` and `:latest` tags to Artifact Registry.
   - **3. Deploy to Cloud Run:** Creates/updates the Cloud Run service with:
     - `--port 8080` (matches Streamlit server port)
     - `--memory 2Gi` and `--cpu 1` (fits PyTorch, embeddings, FAISS, and PDF parsing)
     - `--cpu-boost` (speeds up container startup)
     - `--min-instances 0` (scales to zero when idle so you pay nothing between sessions)
     - `--max-instances 2` (caps scaling for cost safety)
     - `--session-affinity` (pins a user's WebSocket and in-memory FAISS index to one instance during a session)
   - **4. Verify & Health Check:** Tests `<LIVE_URL>/_stcore/health` and prints your **Live App URL** in the GitHub Actions run summary.
3. Click the **Live App URL** in the GitHub Actions summary (or view it in **GCP Console -> Cloud Run -> research-assistant**).

---

## 5. Optional: `gcloud` Console Terminal Commands (If Needed)

If you prefer running commands in a local **`gcloud` terminal** (after installing the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) and running `gcloud auth login`) instead of clicking through the GCP Console in Steps 2–6, you can run the equivalent commands below.

### Bash (macOS / Linux / Git Bash)

```bash
# Set your values
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"
export REPOSITORY="research-assistant"
export GITHUB_REPO="your-github-username/your-repo-name"
export GROQ_API_KEY="gsk_your_actual_key"

gcloud config set project "$PROJECT_ID"

# Step 2: Enable required APIs
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  iam.googleapis.com \
  iamcredentials.googleapis.com \
  sts.googleapis.com

# Step 3: Create Artifact Registry repository
gcloud artifacts repositories create "$REPOSITORY" \
  --repository-format=docker \
  --location="$REGION" \
  --description="Docker images for ResearchMind"

# Step 4: Store secret & create least-privilege runtime SA
printf "%s" "$GROQ_API_KEY" | gcloud secrets create groq-api-key --data-file=-

gcloud iam service-accounts create sa-research-runtime \
  --display-name="ResearchMind Cloud Run Runtime SA"

export RUNTIME_SA="sa-research-runtime@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud secrets add-iam-policy-binding groq-api-key \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/secretmanager.secretAccessor"

# Step 5: Create GitHub deployer SA & assign roles
gcloud iam service-accounts create sa-github-deployer \
  --display-name="GitHub Actions Cloud Run Deployer"

export DEPLOYER_SA="sa-github-deployer@${PROJECT_ID}.iam.gserviceaccount.com"

for role in \
  roles/run.admin \
  roles/artifactregistry.writer \
  roles/cloudbuild.builds.editor \
  roles/cloudbuild.builds.builder \
  roles/storage.admin \
  roles/serviceusage.serviceUsageConsumer \
  roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${DEPLOYER_SA}" \
    --role="$role"
done

# Step 6: Configure Workload Identity Federation
gcloud iam workload-identity-pools create "github-actions-pool" \
  --location="global" \
  --display-name="GitHub Actions Pool"

gcloud iam workload-identity-pools providers create-oidc "github-actions-provider" \
  --location="global" \
  --workload-identity-pool="github-actions-pool" \
  --display-name="GitHub Actions Provider" \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition="assertion.repository=='${GITHUB_REPO}'"

export PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format="value(projectNumber)")
export WIP_POOL="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/github-actions-pool"

gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER_SA" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/${WIP_POOL}/attribute.repository/${GITHUB_REPO}"

# Print values to copy into GitHub Repository Variables
echo "GCP_PROJECT_ID=$PROJECT_ID"
echo "GCP_REGION=$REGION"
echo "GCP_REPOSITORY=$REPOSITORY"
echo "GCP_SERVICE_ACCOUNT=$DEPLOYER_SA"
echo "GCP_RUNTIME_SERVICE_ACCOUNT=$RUNTIME_SA"
echo "GCP_WORKLOAD_IDENTITY_PROVIDER=$(gcloud iam workload-identity-pools providers describe github-actions-provider --location=global --workload-identity-pool=github-actions-pool --format='value(name)')"
```

### Windows PowerShell (`gcloud` Terminal)

```powershell
$PROJECT_ID = "your-gcp-project-id"
$REGION = "us-central1"
$REPOSITORY = "research-assistant"
$GITHUB_REPO = "your-github-username/your-repo-name"
$GROQ_API_KEY = "gsk_your_actual_key"

gcloud config set project $PROJECT_ID

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com

gcloud artifacts repositories create $REPOSITORY --repository-format=docker --location=$REGION --description="Docker images for ResearchMind"

$GROQ_API_KEY | Out-File -FilePath groq_key.tmp -Encoding ascii -NoNewline
gcloud secrets create groq-api-key --data-file=groq_key.tmp
Remove-Item groq_key.tmp

gcloud iam service-accounts create sa-research-runtime --display-name="ResearchMind Cloud Run Runtime SA"
$RUNTIME_SA = "sa-research-runtime@$PROJECT_ID.iam.gserviceaccount.com"
gcloud secrets add-iam-policy-binding groq-api-key --member="serviceAccount:$RUNTIME_SA" --role="roles/secretmanager.secretAccessor"

gcloud iam service-accounts create sa-github-deployer --display-name="GitHub Actions Cloud Run Deployer"
$DEPLOYER_SA = "sa-github-deployer@$PROJECT_ID.iam.gserviceaccount.com"

foreach ($role in @(
  "roles/run.admin",
  "roles/artifactregistry.writer",
  "roles/cloudbuild.builds.editor",
  "roles/cloudbuild.builds.builder",
  "roles/storage.admin",
  "roles/serviceusage.serviceUsageConsumer",
  "roles/iam.serviceAccountUser"
)) {
  gcloud projects add-iam-policy-binding $PROJECT_ID --member="serviceAccount:$DEPLOYER_SA" --role=$role
}

gcloud iam workload-identity-pools create "github-actions-pool" --location="global" --display-name="GitHub Actions Pool"
gcloud iam workload-identity-pools providers create-oidc "github-actions-provider" --location="global" --workload-identity-pool="github-actions-pool" --display-name="GitHub Actions Provider" --issuer-uri="https://token.actions.githubusercontent.com" --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository,attribute.ref=assertion.ref" --attribute-condition="assertion.repository=='$GITHUB_REPO'"

$PROJECT_NUMBER = gcloud projects describe $PROJECT_ID --format="value(projectNumber)"
$WIP_POOL = "projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github-actions-pool"
gcloud iam service-accounts add-iam-policy-binding $DEPLOYER_SA --role="roles/iam.workloadIdentityUser" --member="principalSet://iam.googleapis.com/$WIP_POOL/attribute.repository/$GITHUB_REPO"

$WIP_PROVIDER = gcloud iam workload-identity-pools providers describe github-actions-provider --location=global --workload-identity-pool=github-actions-pool --format="value(name)"
Write-Host "GCP_PROJECT_ID=$PROJECT_ID"
Write-Host "GCP_REGION=$REGION"
Write-Host "GCP_REPOSITORY=$REPOSITORY"
Write-Host "GCP_SERVICE_ACCOUNT=$DEPLOYER_SA"
Write-Host "GCP_RUNTIME_SERVICE_ACCOUNT=$RUNTIME_SA"
Write-Host "GCP_WORKLOAD_IDENTITY_PROVIDER=$WIP_PROVIDER"
```

---

## 6. Day-2 Maintenance & Troubleshooting

### Updating `GROQ_API_KEY` later
1. Go to **Secret Manager -> groq-api-key -> + New Version**, paste the new key, and save.
2. Re-run **Deploy to Cloud Run** in GitHub Actions (or create a new revision in Cloud Run) so active instances pick up `latest`.

### Viewing application logs
- In **GCP Console -> Cloud Run -> research-assistant -> Logs**, you can inspect live startup, PDF indexing, and retrieval logs.

### Removing all resources (to avoid any future charges)
- Delete the Cloud Run service (`Cloud Run -> research-assistant -> Delete`), the Artifact Registry repository (`Artifact Registry -> research-assistant -> Delete`), and the secret (`Secret Manager -> groq-api-key -> Delete`).

### Common Issues & Fixes

| Issue | Likely Cause | Fix |
|---|---|---|
| Billing / `FAILED_PRECONDITION` error enabling APIs | Project is not linked to a billing account. | Open **Billing** in GCP Console, link a billing account to the project, and retry Step 2. |
| `Permission denied` accessing `groq-api-key` | `sa-research-runtime` lacks `Secret Manager Secret Accessor`, or `GCP_RUNTIME_SERVICE_ACCOUNT` is unset. | Grant `roles/secretmanager.secretAccessor` on `groq-api-key` to `sa-research-runtime` and set `GCP_RUNTIME_SERVICE_ACCOUNT` in GitHub Variables. |
| `google-github-actions/auth` fails in GitHub Actions | `assertion.repository` does not match exact `owner/repo` casing, or `GCP_WORKLOAD_IDENTITY_PROVIDER` has a typo. | Verify exact `owner/repo` spelling in the WIF provider condition and double-check the copied provider string. |
| `gcloud builds submit` fails with permission / staging bucket error | `sa-github-deployer` lacks Cloud Build or Storage permissions, or `cloudbuild.googleapis.com` is disabled. | Confirm `cloudbuild.googleapis.com` is enabled and `sa-github-deployer` has `cloudbuild.builds.editor`, `cloudbuild.builds.builder`, `storage.admin`, `serviceusage.serviceUsageConsumer`, and `iam.serviceAccountUser`. |
| First visit takes 10–20 seconds after being idle | Normal Cloud Run **cold start** from `--min-instances 0`. | Expected for scale-to-zero hosting; set `--min-instances 1` in `.github/workflows/deploy.yml` if you want an always-warm instance. |
