import os
import json
import pickle
from math import ceil, floor

import cv2
import rasterio
import numpy as np
from rasterio.windows import Window
from rasterio.transform import rowcol

from src.ref import simplify_polygon


def find_four_corners(data):
    print("定位有效区域的四个角点...")
    # 定位有效区域的四个角点，并从左上角点开始，按逆时针顺序返回
    contours, _ = cv2.findContours(
        image=np.uint8(data > 30),
        mode=cv2.RETR_EXTERNAL,
        method=cv2.CHAIN_APPROX_SIMPLE,
    )
    largest_contour = max(contours, key=cv2.contourArea)  # 找到最大的轮廓
    epsilon = 0.02 * cv2.arcLength(largest_contour, True)  # 近似精度参数
    # 轮廓近似：将轮廓形状近似为顶点较少的另一个形状
    result = (
        cv2.approxPolyDP(largest_contour, epsilon, True)
        .reshape(4, 2)
        .astype(np.float32)
    )
    print("\t定位成功，角点为：", result.tolist())
    return result


def calc_dst_size(corners):
    print("计算目标区域尺寸...")
    lt, lb, rb, rt = corners
    dl, db, dr, dt = [np.linalg.norm(_) for _ in (lt - lb, lb - rb, rb - rt, lt - rt)]
    result = int((dl + dr) / 2), int((db + dt) / 2)
    print(f"\t目标区域有{result[0]}行，{result[1]}列")
    return result


def calc_pt_mat(src, dst_size):
    print("获取变换矩阵（用于检索原图区域）...")
    h, w = dst_size
    dst = np.array([[0, 0], [0, h], [w, h], [w, 0]])
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))


def inv_pt_trans(pts2, m):
    # 1. 计算逆变换矩阵
    m_inv = np.linalg.inv(m)
    # 2. 将点集转换为齐次坐标 (添加z=1)
    n = pts2.shape[0]
    pts2_homogeneous = np.hstack([pts2, np.ones((n, 1))])
    # 3. 应用逆变换 (矩阵乘法)
    transformed = pts2_homogeneous @ m_inv.T
    # 4. 执行齐次除法 (除以w分量)
    w = transformed[:, 2:3]
    # 避免除以零
    w[w == 0] = np.finfo(float).eps
    pts1_homogeneous = transformed / w
    # 5. 提取二维坐标
    pts1 = pts1_homogeneous[:, :2]
    return pts1.astype(np.float32)


def block_stream(dst_size, chunk_size, m):
    print("分块生成目标区域...")
    h, w = dst_size
    rows, cols = ceil(h / chunk_size), ceil(w / chunk_size)
    for row in range(rows):
        print("\n", row, end="")
        for col in range(cols):
            print("■", end="")
            y1_dst = row * chunk_size
            y2_dst = min(y1_dst + chunk_size, h)
            x1_dst = col * chunk_size
            x2_dst = min(x1_dst + chunk_size, w)
            pts_dst = np.array(
                [
                    [x1_dst, y1_dst],
                    [x1_dst, y2_dst],
                    [x2_dst, y2_dst],
                    [x2_dst, y1_dst],
                ],
                dtype=np.float32,
            )
            pts_src = inv_pt_trans(pts_dst, m)
            x1_src, x2_src = floor(pts_src[:, 0].min()), ceil(pts_src[:, 0].max())
            y1_src, y2_src = floor(pts_src[:, 1].min()), ceil(pts_src[:, 1].max())
            pts_src[:, 0] -= x1_src
            pts_src[:, 1] -= y1_src
            yield (
                pts_src,
                (y1_dst, y2_dst, x1_dst, x2_dst),
                Window(x1_src, y1_src, x2_src - x1_src, y2_src - y1_src),
            )


def img_dst_stream(src, chunk_size, blocks, division):
    patch_corners = np.array(
        [
            [0, 0],
            [0, chunk_size],
            [chunk_size, chunk_size],
            [chunk_size, 0],
        ],  # lt, lb, rb, rt
        dtype=np.float32,
    )
    for pts_src, dst_position, window in blocks:
        img_src = np.ascontiguousarray(
            src.read(window=window).transpose(1, 2, 0).copy()
        )
        img_src = int16_uint8(img_src, division)
        img_dst = warp_img(pts_src, patch_corners, chunk_size, img_src)
        yield img_dst, dst_position


def int16_uint8(img, division):
    return np.clip((img / division), a_min=0, a_max=255).astype(np.uint8)


def warp_img(pts_src, pts_dst, d, img_src):
    pt_mat = cv2.getPerspectiveTransform(pts_src, pts_dst)
    return cv2.warpPerspective(img_src, pt_mat, (d, d))


def process_image(dst_size, images, dst_dir, name):
    print("正在生成结果图像...")
    res_img = np.zeros([*dst_size, 3], dtype=np.uint8)
    for img_dst, dst_position in images:
        y1, y2, x1, x2 = dst_position
        try:
            res_img[y1:y2, x1:x2] = img_dst
        except ValueError:
            h, w = res_img[y1:y2, x1:x2, 0].shape
            res_img[y1:y2, x1:x2] = img_dst[:h, :w]
    print("\n结果文件写入中...")
    cv2.imwrite(os.path.join(dst_dir, name + ".jpg"), res_img)


def has_area(polygon):
    x, y = polygon.transpose()
    return len(np.unique(x)) > 2 and len(np.unique(y)) > 2


def get_bbox(pts):
    x, y = pts.transpose()
    return x.min(), y.min(), x.max(), y.max()


def process_label(label_path, transform, pt_mat, dst_size, dst_dir, name):
    print("加工label...")
    with open(label_path, "rb") as f:
        label = pickle.load(f)
    # 将标注中的原始坐标转换成tif文件中的像素坐标
    y, x = rowcol(transform, *label["coordinates"].transpose())
    px_src = np.stack([x, y], -1).reshape([-1, 1, 2]).astype(np.float32)
    # 将tif文件中的像素坐标转换成目标图中的像素坐标
    px_dst = cv2.perspectiveTransform(px_src, pt_mat).reshape(-1, 2)
    # 用目标图区域截断上述像素坐标
    x = np.clip(px_dst[:, 0], a_min=0, a_max=dst_size[1])
    y = np.clip(px_dst[:, 1], a_min=0, a_max=dst_size[0])
    pts = np.stack([x, y], -1)
    # 筛选剩余面积非0的
    pairs = [
        (simplify_polygon(_), get_bbox(_))
        for _ in np.split(pts, label["splitter"])
        if has_area(_)
    ]
    polygons, bboxes = zip(*pairs)
    with open(os.path.join(dst_dir, name + ".pkl"), "wb") as f:
        pickle.dump(
            {
                "polygons": np.array(polygons, dtype=object),
                "bboxes": np.array(bboxes),
            },
            f,
        )


def preprocess(src_path, dst_path):
    with open(src_path, encoding="utf-8") as f:
        features = json.load(f)["features"]
    polygons = [np.array(_["geometry"]["coordinates"][0][0]) for _ in features]
    splitter = np.cumsum([len(_) for _ in polygons])[:-1]
    coordinates = np.concatenate(polygons)
    with open(dst_path, "wb") as f:
        pickle.dump({"splitter": splitter, "coordinates": coordinates}, f)


def process(
    label_path,
    tiff_path,
    dst_dir,
    division_map,
    chunk_size=1024,
    do_img_process=True,
):
    name = os.path.splitext(os.path.basename(tiff_path))[0]
    os.makedirs(dst_dir, exist_ok=True)
    print("加载tif文件...")
    src = rasterio.open(tiff_path)
    corners = find_four_corners(src.read(2))
    dst_size = calc_dst_size(corners)
    m = calc_pt_mat(corners, dst_size)
    process_label(label_path, src.transform, m, dst_size, dst_dir, name)
    if do_img_process:
        process_image(
            dst_size=dst_size,
            images=img_dst_stream(
                src=src,
                chunk_size=chunk_size,
                blocks=block_stream(dst_size, chunk_size, m),
                division=division_map[name],
            ),
            dst_dir=dst_dir,
            name=name,
        )
    src.close()


if __name__ == "__main__":
    # preprocess(src_path="D:/data/train/pond/label.json", dst_path="label.pkl")
    process(
        label_path="label.pkl",
        tiff_path="org/1.tif",
        # tiff_path="D:/data/train/pond/original/images/1.tif",
        dst_dir="data",
        division_map={"1": 16, "2": 1, "3": 4},
        chunk_size=512,
        do_img_process=True,
    )
