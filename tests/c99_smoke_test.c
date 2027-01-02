#include "assistvoxflow/assistvoxflow.h"
#include <string.h>

int main(void) {
    if (avf_abi_version() != AVF_ABI_VERSION) return 1;
    if (strcmp(avf_version(), AVF_VERSION_STRING) != 0) {
        return 1;
    }
    avf_capabilities_t capabilities = {0};
    capabilities.struct_size = sizeof(capabilities);
    if (avf_get_capabilities(&capabilities) != AVF_OK ||
        capabilities.abi_version != AVF_ABI_VERSION) {
        return 1;
    }
    avf_stt_config_t config = avf_stt_config_default();
    return config.struct_size != sizeof(config);
}
