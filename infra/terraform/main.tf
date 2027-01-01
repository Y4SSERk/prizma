# The kind cluster, its namespace and every secret. The app itself is in infra/k8s (Kustomize).

resource "kind_cluster" "this" {
  name           = var.cluster_name
  node_image     = var.node_image
  wait_for_ready = true

  kind_config {
    kind        = "Cluster"
    api_version = "kind.x-k8s.io/v1alpha4"

    node {
      role = "control-plane"
      extra_port_mappings {
        container_port = 30443 # Caddy's NodePort, the only way in
        host_port      = var.https_port
        listen_address = "127.0.0.1"
      }
    }
  }
}

provider "kubernetes" {
  host                   = kind_cluster.this.endpoint
  cluster_ca_certificate = kind_cluster.this.cluster_ca_certificate
  client_certificate     = kind_cluster.this.client_certificate
  client_key             = kind_cluster.this.client_key
}

resource "kubernetes_namespace_v1" "app" {
  metadata {
    name = var.namespace
    labels = {
      # Kubernetes itself refuses a pod that runs as root or keeps privileges.
      "pod-security.kubernetes.io/enforce" = "restricted"
    }
  }
}

# --- generated secrets ----------------------------------------------------------------------------

resource "random_password" "postgres" {
  length  = 32
  special = false # it goes into a URL
}

resource "tls_private_key" "jwt" {
  algorithm = "RSA"
  rsa_bits  = 2048
}

locals {
  # Least privilege: one key per caller, with only the scopes it needs (spec section 5).
  api_keys = {
    inference-core    = ["keys:read"]
    content-inference = ["predict:read"]
    content-core      = ["keys:read"]
    core              = ["predict:read", "quiz:read", "exams:write", "owners:delete"]
  }
  database_url = "postgresql+asyncpg://prizma:${random_password.postgres.result}@postgres:5432/prizma"
}

resource "random_password" "api_key" {
  for_each = local.api_keys
  length   = 43
  special  = false
}

resource "kubernetes_secret_v1" "app" {
  for_each = {
    postgres = {
      POSTGRES_PASSWORD = random_password.postgres.result
    }
    core = {
      DATABASE_URL = local.database_url
      CORE_API_KEY = random_password.api_key["core"].result
    }
    # Read once by core's init container, which stores only the hashes.
    api-keys-seed = {
      API_KEYS_SEED = jsonencode([
        for name, scopes in local.api_keys :
        { name = name, scopes = scopes, key = random_password.api_key[name].result }
      ])
    }
    jwt = {
      "jwt_private.pem" = tls_private_key.jwt.private_key_pem_pkcs8
      "jwt_public.pem"  = tls_private_key.jwt.public_key_pem
    }
    content = {
      DATABASE_URL         = local.database_url
      CONTENT_CORE_API_KEY = random_password.api_key["content-core"].result
    }
    content-worker = {
      DATABASE_URL              = local.database_url
      CONTENT_INFERENCE_API_KEY = random_password.api_key["content-inference"].result
      LLM_PRIMARY_KEY           = var.llm_primary_key
    }
    inference = {
      INFERENCE_CORE_API_KEY = random_password.api_key["inference-core"].result
    }
  }

  metadata {
    name      = each.key
    namespace = kubernetes_namespace_v1.app.metadata[0].name
  }
  data = each.value
}
