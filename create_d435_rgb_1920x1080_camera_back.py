from pxr import Gf, Sdf, Usd, UsdGeom, UsdRender


CAMERA_PATH = "/World/D435_RGB_Camera_Back"
RENDER_PRODUCT_PATH = "/Render/Products/D435_RGB_1920x1080_Back"
RESOLUTION = (1920, 1080)

FX = 1365.969970703125
FY = 1363.814208984375
CX = 973.6681518554688
CY = 555.0886840820312

POSITION = (-0.8, 0.35, 1.05)
ORIENTATION_WXYZ = (
    0.6532814824381883,
    0.27059805007309845,
    -0.2705980500730985,
    -0.6532814824381882,
)

LENS_ATTRIBUTES = {
    "focalLength": (Sdf.ValueTypeNames.Float, 1.899999976158142),
    "horizontalAperture": (Sdf.ValueTypeNames.Float, 2.6706297397613525),
    "verticalAperture": (Sdf.ValueTypeNames.Float, 1.5022292137145996),
    "horizontalApertureOffset": (Sdf.ValueTypeNames.Float, 0.0),
    "verticalApertureOffset": (Sdf.ValueTypeNames.Float, 0.0),
    "focusDistance": (Sdf.ValueTypeNames.Float, 1.0),
    "fStop": (Sdf.ValueTypeNames.Float, 0.0),
    "clippingRange": (Sdf.ValueTypeNames.Float2, Gf.Vec2f(0.009999999776482582, 10000000.0)),
    "projection": (Sdf.ValueTypeNames.Token, "perspective"),
}


def create_d435_rgb_camera_back(stage=None, camera_path=CAMERA_PATH,
                           render_product_path=RENDER_PRODUCT_PATH):
    if stage is None:
        import omni.usd
        stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("请先打开目标场景，再运行脚本。")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("要保持位置数值和物理距离完全相同，目标场景必须使用米单位。")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise ValueError("参考相机采用 Z 向上的场景；请在同样的坐标系中运行。")

    path = Sdf.Path(camera_path)
    if not path.IsAbsolutePath() or not path.IsPrimPath():
        raise ValueError("camera_path 必须是绝对 prim 路径。")
    if stage.GetPrimAtPath(path):
        raise ValueError(f"{path} 已存在，请更改 CAMERA_PATH，避免覆盖其他相机。")
    if stage.GetPrimAtPath(render_product_path):
        raise ValueError(f"{render_product_path} 已存在，请更改 RENDER_PRODUCT_PATH。")

    parent_path = path.GetParentPath()
    parent = stage.GetPrimAtPath(parent_path)
    while not parent and parent_path != Sdf.Path.absoluteRootPath:
        parent_path = parent_path.GetParentPath()
        parent = stage.GetPrimAtPath(parent_path)
    if parent and parent != stage.GetPseudoRoot():
        parent_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(parent)
        if parent_matrix != Gf.Matrix4d(1.0):
            raise ValueError("相机父节点具有世界变换；请将相机放在无变换父节点下，以保持外参一致。")

    with Usd.EditContext(stage, stage.GetRootLayer()):
        camera = UsdGeom.Camera.Define(stage, path)
        prim = camera.GetPrim()
        if not prim.ApplyAPI("OmniLensDistortionOpenCvPinholeAPI"):
            raise RuntimeError("请在 Isaac Sim 中启用 omni.usd.schema.omni_lens_distortion 扩展。")

        for name, (value_type, value) in LENS_ATTRIBUTES.items():
            prim.CreateAttribute(name, value_type, custom=False).Set(value)
        prim.CreateAttribute("stereoRole", Sdf.ValueTypeNames.Token,
                             custom=False, variability=Sdf.VariabilityUniform).Set("mono")

        camera.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*POSITION))
        w, x, y, z = ORIENTATION_WXYZ
        camera.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        camera.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 1.0))

        prim.GetAttribute("omni:lensdistortion:model").Set("opencvPinhole")
        prefix = "omni:lensdistortion:opencvPinhole:"
        for name, value in {"fx": FX, "fy": FY, "cx": CX, "cy": CY}.items():
            prim.GetAttribute(prefix + name).Set(value)
        prim.GetAttribute(prefix + "imageSize").Set(Gf.Vec2i(*RESOLUTION))
        for name in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4"):
            prim.GetAttribute(prefix + name).Set(0.0)

        prim.CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool, custom=False).Set(False)
        prim.CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d,
                             custom=True, variability=Sdf.VariabilityUniform).Set(
                                 Gf.Vec3d(0.0, 0.0, -0.991438745808781))

        product = UsdRender.Product.Define(stage, render_product_path)
        product.CreateResolutionAttr().Set(Gf.Vec2i(*RESOLUTION))
        product.CreateCameraRel().SetTargets([path])
        product.CreatePixelAspectRatioAttr().Set(1.0)
        product.CreateProductTypeAttr().Set("raster")
        product.CreateProductNameAttr().Set("D435_RGB_1920x1080_Back")
        color_var_path = "/Render/Vars/D435_RGB_Back_LdrColor"
        color_var = UsdRender.Var.Define(stage, color_var_path)
        color_var.CreateSourceNameAttr().Set("LdrColor")
        color_var.CreateSourceTypeAttr().Set("raw")
        color_var.CreateDataTypeAttr().Set("color4f")
        product.CreateOrderedVarsRel().SetTargets([Sdf.Path(color_var_path)])

    return camera, product


def main():
    camera, product = create_d435_rgb_camera_back()
    from omni.kit.viewport.utility import get_active_viewport
    viewport = get_active_viewport()
    if viewport is not None:
        viewport.camera_path = camera.GetPath()
        viewport.set_texture_resolution(RESOLUTION)
    print(f"相机已创建：{camera.GetPath()}")
    print(f"RenderProduct：{product.GetPath()}，分辨率：{RESOLUTION}")
    print(f"K = [[{FX}, 0, {CX}], [0, {FY}, {CY}], [0, 0, 1]]")
    print(f"位置：{POSITION}，四元数(w,x,y,z)：{ORIENTATION_WXYZ}")


if __name__ == "__main__":
    main()
