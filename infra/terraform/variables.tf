variable "cluster_name" {
  type    = string
  default = "prizma"
}

variable "node_image" {
  type        = string
  description = "kind node image, pinned by digest"
  default     = "kindest/node:v1.35.8@sha256:07b2536e30b803ed61d1677a79df6115f798ce64c80f9e22f6ed45afd09323c0"
}

variable "https_port" {
  type        = number
  description = "Port on this machine for the app (Compose uses 8443)"
  default     = 9443
}

variable "namespace" {
  type    = string
  default = "prizma"
}

variable "llm_primary_key" {
  type        = string
  description = "Groq API key; leave empty with the mock LLM. Set it with TF_VAR_llm_primary_key."
  default     = ""
  sensitive   = true
}
