// Single source of truth for the CyNAFR compute programs compiled to SPIR-V 1.6.
// Format: CYNAFR_PROGRAM(name, source_file, entry_point, profile, capabilities, defines)

CYNAFR_PROGRAM(morph_apply,           "morph_apply.slang",           "morphApplyMain",          "spirv_1_6", "", "")
CYNAFR_PROGRAM(morph_face_normals,    "morph_face_normals.slang",    "morphFaceNormalsMain",    "spirv_1_6", "", "")
CYNAFR_PROGRAM(morph_vertex_normals,  "morph_vertex_normals.slang",  "morphVertexNormalsMain",  "spirv_1_6", "", "")
CYNAFR_PROGRAM(gather_windows,        "gather_windows.slang",        "gatherWindowsMain",       "spirv_1_6", "", "")
CYNAFR_PROGRAM(velocity_loss_grad,    "velocity_loss_grad.slang",    "velocityLossGradMain",    "spirv_1_6", "", "")
