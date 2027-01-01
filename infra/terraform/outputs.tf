output "context" {
  value = "kind-${kind_cluster.this.name}"
}

output "url" {
  value = "https://localhost:${var.https_port}"
}
