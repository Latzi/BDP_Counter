import cv2
import numpy as np
import shutil
import os


cFLIP = 1
cLIGHT = 2
cFULL_ROTATION = 4
cBRIGHTNESS = 8
cCONTRAST = 16
cEQUALIZATION = 32
cBLUR = 64
cZOOM = 128


def change_brightness(img, brightness):
    gray = img.astype('float32')
    # shift pixel intensity by a constant
    gray += brightness
    # another option is to use a factor value > 1:
    # gray *= factor_intensity
    # clip pixel intensity to be in range [0, 255]
    gray = np.clip(gray, 0, 255)
    # change type back to 'uint8'
    gray = gray.astype('uint8')
    return gray


def automatic_brightness_and_contrast(image, clip_hist_percent=1):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Calculate grayscale histogram
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist_size = len(hist)

    # Calculate cumulative distribution from the histogram
    accumulator = []
    accumulator.append(float(hist[0]))
    for index in range(1, hist_size):
        accumulator.append(accumulator[index - 1] + float(hist[index]))

    # Locate points to clip
    maximum = accumulator[-1]
    clip_hist_percent *= (maximum / 100.0)
    clip_hist_percent /= 2.0

    # Locate left cut
    minimum_gray = 0
    while accumulator[minimum_gray] < clip_hist_percent:
        minimum_gray += 1

    # Locate right cut
    maximum_gray = hist_size - 1
    while accumulator[maximum_gray] >= (maximum - clip_hist_percent):
        maximum_gray -= 1

    # Calculate alpha and beta values
    alpha = 255 / (maximum_gray - minimum_gray)
    beta = -minimum_gray * alpha

    '''
    # Calculate new histogram with desired range and show histogram 
    new_hist = cv2.calcHist([gray],[0],None,[256],[minimum_gray,maximum_gray])
    plt.plot(hist)
    plt.plot(new_hist)
    plt.xlim([0,256])
    plt.show()
    '''

    auto_result = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return (auto_result, alpha, beta)


def rotate_image(image, angle):
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
    return result


def data_light_augmentation(folder):
    brightness = [i for i in range(-50, 51, 10)]
    contrast = [i/10 for i in range(10, 16)]
    images = os.listdir(folder)

    for img_name in images:
        if ".txt" not in img_name:
            img_path = os.path.join(folder, img_name)
            img_name, _ = os.path.splitext(img_name)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (500, 500), cv2.INTER_AREA)
            for idx, br in enumerate(brightness):
                img_bright = change_brightness(img, br)
                output_img_name = f"{img_name}_bright_{idx}.jpg"
                output_file = os.path.join(folder, output_img_name)
                cv2.imwrite(output_file, img_bright)

                annotation = os.path.join(folder, f"{img_name}.txt")
                output_annotation_name = f"{img_name}_bright_{idx}.txt"
                out_annotation = os.path.join(folder, output_annotation_name)
                if os.path.exists(annotation):
                    print(f"copy file {annotation}")
                    shutil.copyfile(annotation, out_annotation)

                print(output_img_name)

            for idx, ct in enumerate(contrast):
                alpha = ct  # Contrast control (1.0-3.0)
                beta = 0  # Brightness control (0-100)
                img_contrast = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
                output_img_name = f"{img_name}_contrast_{idx}.jpg"
                output_file = os.path.join(folder, output_img_name)
                cv2.imwrite(output_file, img_contrast)

                annotation = os.path.join(folder, f"{img_name}.txt")
                output_annotation_name = f"{img_name}_contrast_{idx}.txt"
                out_annotation = os.path.join(folder, output_annotation_name)
                if os.path.exists(annotation):
                    print(f"copy file {annotation}")
                    shutil.copyfile(annotation, out_annotation)

                print("Finished : ", output_img_name)


def data_augmentation(folder, ctype):

    img_names = os.listdir(folder)
    blur_dim = 5
    for img_name in img_names:
        augmented = []
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)
        if ctype & cFLIP != 0:
            img_fv = cv2.flip(img, 0)
            img_fh = cv2.flip(img, 1)
            img_r90 = cv2.rotate(img, cv2.cv2.ROTATE_90_CLOCKWISE)
            img_rn90 = cv2.rotate(img, cv2.cv2.ROTATE_90_COUNTERCLOCKWISE)
            img_r180 = cv2.rotate(img, cv2.cv2.ROTATE_180)
            augmented += [img_fv, img_fh, img_r90, img_r180, img_rn90]

        elif ctype & cBRIGHTNESS != 0:
            # convert data type
            img_b30 = change_brightness(img, 15)
            img_bn30 = change_brightness(img, -15)
            augmented += [img_b30, img_bn30]

        if ctype & cFULL_ROTATION != 0:
            for i in range(10):
                augmented.append(rotate_image(img, i*10))

        if ctype & cBLUR != 0:
            blur = cv2.blur(img, (blur_dim, blur_dim))
            gblur = cv2.GaussianBlur(img, (blur_dim, blur_dim), 0)
            mblur = cv2.medianBlur(img, blur_dim)
            bilateral_b = cv2.bilateralFilter(img, 9, 75, 75)
            augmented += [blur, gblur, mblur, bilateral_b]

        if ctype & cZOOM != 0:
            pass

        for index, aug in enumerate(augmented):
            img_out = str(img_name.split(".")[0]) + str(index) + "dxdx.jpg"
            cv2.imwrite(os.path.join(folder, img_out), aug)


def decompose_video(video, output, skip_rates=2, save=True):
    cap = cv2.VideoCapture(video)
    img_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            if skip_rates:
                if not img_idx % skip_rates:
                    if save:
                        cv2.imwrite(os.path.join(output, f'image_{img_idx}.jpg'), frame)
                    else:
                        cv2.imshow("frame", frame)
                        cv2.waitKey()
            else:
                if save:
                    cv2.imwrite(os.path.join(output, f'image_{img_idx}.jpg'), frame)
                else:
                    cv2.imshow("frame", frame)
                    cv2.waitKey()
            img_idx += 1


def create_init_label(folder, reference):
    ref_path = os.path.join(folder, reference)
    with open(ref_path, "r") as file:
        data = file.read()

    list_dir = [file for file in os.listdir(folder) if file.lower().endswith('bmp')]
    for img in list_dir:
        name, _ = os.path.splitext(img)
        if name != reference:
            path = os.path.join(folder, f"{name}.txt")
            with open(path, "w") as file:
                file.write(data)


def change_images_name(folder, output, label):
    list_dir = [file for file in os.listdir(folder) if file.lower().endswith('bmp')]
    for idx, img in enumerate(list_dir):
        img_path = os.path.join(folder, img)
        name, _ = os.path.splitext(img)
        txt_path = os.path.join(folder, name+".txt")
        _img = cv2.imread(img_path)
        output_img_path = os.path.join(output, f"{label}_{idx}.jpg")
        output_txt_path = os.path.join(output, f"{label}_{idx}.txt")
        cv2.imwrite(output_img_path, _img)
        if os.path.exists(txt_path):
            shutil.copyfile(txt_path, output_txt_path)


def _make_directories(directories):
    if type(directories) is list:
        for directory in directories:
            if not os.path.exists(directory):
                os.mkdir(directory)
    else:
        raise Exception("the paramter should be a list")


def image_splitter(folder):
    output_folder = os.path.join(folder, "split_res")
    lt_folder = os.path.join(output_folder, "left_top")
    rt_folder = os.path.join(output_folder, "right_top")
    rb_folder = os.path.join(output_folder, "right_bottom")
    lb_folder = os.path.join(output_folder, "left_bottom")

    _make_directories([output_folder, lt_folder, rt_folder, rb_folder, lb_folder])
    images = [image for image in os.listdir(folder) if image.lower().endswith((".png", ".jpeg", ".jpg", ".bmp"))]

    for image in images:
        img_path = os.path.join(folder, image)
        img_name = image.split(".")[0]
        img = cv2.imread(img_path)
        imgH, imgW, _ = img.shape
        im_lt = img[:int(imgH/2), :int(imgW/2)]
        im_rt = img[:int(imgH/2), int(imgW/2):]
        im_rb = img[int(imgH/2):, int(imgW/2):]
        im_lb = img[int(imgH/2):, :int(imgW/2)]

        res_images = [im_lt, im_rt, im_rb, im_lb]
        res_folders = [lt_folder, rt_folder, rb_folder, lb_folder]
        for (subfolder, img) in zip(res_folders, res_images):
            output_image_path = os.path.join(subfolder, image)
            cv2.imwrite(output_image_path, img)

        print(f"image {img_name} treated .")


def image_constructor(lt_folder, rt_folder, rb_folder, lb_folder):
    images = [image for image in os.listdir(lt_folder) if image.lower().endswith((".png", ".jpeg", ".jpg", ".bmp"))]
    output_folder = os.path.join(os.path.dirname(lt_folder), "restituted_images")
    _make_directories([output_folder])
    for image in images:
        lt_image = cv2.imread(os.path.join(lt_folder, image))
        rt_image = cv2.imread(os.path.join(rt_folder, image))
        rb_image = cv2.imread(os.path.join(rb_folder, image))
        lb_image = cv2.imread(os.path.join(lb_folder, image))
        if lt_image is not None and rt_image is not None and rb_image is not None and lb_image is not None:
            lt_h, lt_w, _ = lt_image.shape
            rt_h, rt_w, _ = rt_image.shape
            lb_h, lb_w, _ = lb_image.shape
            rb_h, rb_w, _ = rb_image.shape

            full_image = np.zeros((max(lt_h+lb_h, rt_h+rb_h), max(lt_w+rt_w, lb_w+rb_w), 3), dtype=np.uint8)
            full_image[:lt_h, :lt_w] = lt_image[:, :]
            full_image[:lt_h, lt_w:lt_w+rt_w] = rt_image[:, :]
            full_image[rt_h:rt_h+rb_h, lt_w:lt_w+rt_w] = rb_image[:, :]
            full_image[lt_h:lt_h+lb_h, :lb_w] = lb_image[:, :]

            output_image_path = os.path.join(output_folder, image)
            cv2.imwrite(output_image_path, full_image)
            print(f"image {image} treated .")


def annotation_cleaner(folder):
    images = [image for image in os.listdir(folder) if image.lower().endswith((".png", ".jpeg", ".jpg", ".bmp"))]
    output_folder = os.path.join(os.path.dirname(folder), "cleaned_res")
    _make_directories([output_folder])
    if os.path.exists(os.path.join(folder, "classes.txt")):
        shutil.copyfile(os.path.join(folder, "classes.txt"),
                        os.path.join(output_folder, "classes.txt"))

    for image in images:
        img_path = os.path.join(folder, image)
        image_name = image.split(".")[0]
        txt_file = image_name + ".txt"
        txt_path = os.path.join(folder, txt_file)

        shutil.copyfile(img_path, os.path.join(output_folder, image))
        shutil.copyfile(txt_path, os.path.join(output_folder, txt_file))

        print(f"image {image} treated .")


def sub_images_extractor(hr_image, sub_image_size, output_folder):
    if not os.path.exists(output_folder):
        os.mkdir(output_folder)
    
    _, hr_img_name = os.path.split(hr_image)
    hr_img_name, _ = os.path.splitext(hr_img_name)
    _make_directories([output_folder])
    img = cv2.imread(hr_image)
    W_STEP, H_STEP = sub_image_size
    H, W, _ = img.shape
    print(H, W)
    counter = 0
    for i in range(0, W, W_STEP):
        for j in range(0, H, H_STEP):
            sub_img = img[j:j+H_STEP, i:i+W_STEP]
            img_name = f"img_{hr_img_name}_{counter}.jpg"
            img_path = os.path.join(output_folder, img_name)
            print(img_name)
            cv2.imwrite(img_path, sub_img)
            counter += 1


def _transform_annotation(yolo_data, img_dim, annotation, degree=None, center=None):
    dh, dw = img_dim
    output_data = []

    for yolo_line in yolo_data:
        label, x, y, w, h = yolo_line
        label = int(label)
        rw = int(w * dw)
        rh = int(h * dh)
        rx = int((x - w / 2) * dw)
        ry = int((y - h / 2) * dh)
        data = (rx, ry, rw, rh)

        if annotation in [ANNOTATE.BLUR, ANNOTATE.BRIGHTNESS, ANNOTATE.CONTRAST]:
            output_data.append((label, x, y, w, h))

        elif annotation == ANNOTATE.ROTATE_90_COUNTERCLOCKWISE_BOX:
            x, y, w, h = ROTATE_90_COUNTERCLOCKWISE_BOX(data, img_dim)
            x = (x + (w / 2)) / dw
            y = (y + (h / 2)) / dh
            w = w / dw
            h = h / dh

            output_data.append((label, x, y, w, h))

        elif annotation == ANNOTATE.ROTATE_90_CLOCKWISE_BOX:
            x, y, w, h = ROTATE_90_CLOCKWISE_BOX(data, img_dim)
            x = (x + (w / 2)) / dw
            y = (y + (h / 2)) / dh
            w = w / dw
            h = h / dh

            output_data.append((label, x, y, w, h))

        elif annotation == ANNOTATE.ROTATE_180_BOX:
            x, y, w, h = ROTATE_180_BOX(data, img_dim)
            x = (x + (w / 2)) / dw
            y = (y + (h / 2)) / dh
            w = w / dw
            h = h / dh

            output_data.append((label, x, y, w, h))

        elif annotation == ANNOTATE.X_ROTATION_BOX:
            x, y, w, h = X_ROTATION_BOX(data, img_dim, center, degree)

            if (w > rw/3 or w > rh/3) and h > 0:
                x = (x + (w / 2)) / dw
                y = (y + (h / 2)) / dh
                w = w / dw
                h = h / dh

                output_data.append((label, x, y, w, h))

        elif annotation == ANNOTATE.VERTICAL_FLIP_BOX:
            x, y, w, h = VERTICAL_FLIP_BOX(data, img_dim)
            x = (x + (w / 2)) / dw
            y = (y + (h / 2)) / dh
            w = w / dw
            h = h / dh

            output_data.append((label, x, y, w, h))

        elif annotation == ANNOTATE.HORIZONTAL_FLIP_BOX:
            x, y, w, h = HORIZONTAL_FLIP_BOX(data, img_dim)
            x = (x + (w / 2)) / dw
            y = (y + (h / 2)) / dh
            w = w / dw
            h = h / dh

            output_data.append((label, x, y, w, h))


        else:
            output_data.append((label, x, y, w, h))

    return output_data


def _get_annotation(txt_path):
    annotations = []

    if os.path.exists(txt_path):
        with open(txt_path, "r") as file:
            data = file.readlines()

        for line in data:
            values = line.split(" ")
            if len(values) == 5:
                values = [float(value) for value in values]
                annotations.append(values)

            elif len(values) > 5:
                while "" in values:
                    values.remove("")

                if len(values) == 5:
                    values = [float(value) for value in values]
                    annotations.append(values)

    return annotations


def advanced_augmentation(folder, augmentation_types, blur_dim=5, transform_labels=False):
    ctype = augmentation_types
    img_names = [image for image in os.listdir(folder) if image.lower().endswith((".jpg", ".png", ".bmp", ".jpeg"))]

    for img_name in img_names:
        img_label, _ = os.path.splitext(img_name)
        annotation_file = img_label+".txt"
        annotation_path = os.path.join(folder, annotation_file)
        print(annotation_path)
        augmented = []
        transformed_annotations = []
        names = []
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)
        img_size = img.shape[:2]
        if transform_labels:
            annotations = _get_annotation(annotation_path)
        else:
            annotations = []
        print(annotations)
        if ctype & cFLIP != 0:
            img_fv = cv2.flip(img, 0)
            img_fh = cv2.flip(img, 1)

            augmented += [img_fv, img_fh]
            names += ["_vflip", "_hflip"]

            if annotations:
                transformed_annotations += [_transform_annotation(yolo_data=annotations,
                                                                  img_dim=img_size,
                                                                  annotation=ANNOTATE.VERTICAL_FLIP_BOX),
                                            _transform_annotation(yolo_data=annotations,
                                                                  img_dim=img_size,
                                                                  annotation=ANNOTATE.HORIZONTAL_FLIP_BOX),
                                            ]
        if ctype & cBRIGHTNESS != 0:
            # convert data type

            img_b30 = change_brightness(img, 15)
            img_bn30 = change_brightness(img, -15)
            augmented += [img_b30, img_bn30]
            names += ["_br15", "_brn15"]
            if annotations:
                transformed_annotations += [_transform_annotation(yolo_data=annotations,
                                                                  img_dim=img_size,
                                                                  annotation=ANNOTATE.BRIGHTNESS),
                                            _transform_annotation(yolo_data=annotations,
                                                                  img_dim=img_size,
                                                                  annotation=ANNOTATE.BRIGHTNESS)
                                            ]

        if ctype & cCONTRAST != 0:
            beta = 0
            img_cntr1_1 = cv2.convertScaleAbs(img, alpha=1.1, beta=beta)
            img_cntr1_2 = cv2.convertScaleAbs(img, alpha=1.2, beta=beta)
            img_cntr1_3 = cv2.convertScaleAbs(img, alpha=1.3, beta=beta)
            img_cntr1_4 = cv2.convertScaleAbs(img, alpha=1.4, beta=beta)
            augmented += [img_cntr1_1, img_cntr1_2, img_cntr1_3, img_cntr1_4]
            names += ["_ctr1_1", "_ctr1_2", "_ctr1_3", "_ctr1_4"]
            if annotations:
                ctr_annotation = _transform_annotation(yolo_data=annotations,
                                                                  img_dim=img_size,
                                                                  annotation=ANNOTATE.CONTRAST)
                transformed_annotations += [ctr_annotation, ctr_annotation, ctr_annotation, ctr_annotation]

        if ctype & cFULL_ROTATION != 0:
            image_center = tuple(np.array(img.shape[1::-1]) / 2)

            for i in range(10):
                if annotations:
                    augmented.append(rotate_image(img, i * 20))
                    names.append(f"_rot{i*20}deg")
                    transformed_annotations.append(_transform_annotation(yolo_data=annotations,
                                                                      img_dim=img_size,
                                                                      annotation=ANNOTATE.X_ROTATION_BOX,
                                                                      degree= i * 20,
                                                                      center=image_center))
            if annotations:
                augmented.append(rotate_image(img, 90))
                names.append(f"_rot90deg")
                transformed_annotations.append(_transform_annotation(yolo_data=annotations,
                                                                     img_dim=img_size,
                                                                     annotation=ANNOTATE.X_ROTATION_BOX,
                                                                     degree=90,
                                                                     center=image_center))

        if ctype & cBLUR != 0:
            blur = cv2.blur(img, (blur_dim, blur_dim))
            gblur = cv2.GaussianBlur(img, (blur_dim, blur_dim), 0)
            mblur = cv2.medianBlur(img, blur_dim)
            bilateral_b = cv2.bilateralFilter(img, 9, 75, 75)
            augmented += [blur, gblur, mblur, bilateral_b]
            names += ["_blured", "_gblured", "_mblured","_bilatblured"]
            if annotations:
                blur_annotation = _transform_annotation(yolo_data=annotations,
                                                       img_dim=img_size,
                                                       annotation=ANNOTATE.BLUR)
                transformed_annotations += [blur_annotation, blur_annotation, blur_annotation, blur_annotation]

        if ctype & cZOOM != 0:
            pass

        for index, (aug, aug_name) in enumerate(zip(augmented, names)):

            img_out = f"{img_label}{aug_name}.jpg"
            cv2.imwrite(os.path.join(folder, img_out), aug)
            if transformed_annotations:
                annotations = transformed_annotations[index]
                content = ""
                for label, x, y, w, h in annotations:
                    content += f"{label} {x} {y} {w} {h}\n"
                txt_out = f"{img_label}{aug_name}.txt"
                with open(os.path.join(folder, txt_out), "w") as file:
                    file.write(content)


def ROTATE_90_CLOCKWISE_BOX(data, img_size):
    hr, wr = img_size
    x, y, w, h = data
    x_ = hr - y - h
    w_ = h
    y_ = x
    h_ = w
    return x_, y_, w_, h_


def ROTATE_90_COUNTERCLOCKWISE_BOX(data, img_size):
    hr, wr = img_size
    x, y, w, h = data
    x_ = y
    w_ = h
    y_ = wr - x - w
    h_ = w
    return x_, y_, w_, h_


def ROTATE_180_BOX(data, img_size):

    res = ROTATE_90_COUNTERCLOCKWISE_BOX(data, img_size)

    res = ROTATE_90_COUNTERCLOCKWISE_BOX(res, (img_size[1], img_size[0]))

    return res


def HORIZONTAL_FLIP_BOX(data, img_size):
    hr, wr = img_size
    x, y, w, h = data
    x_ = wr - x - w
    w_ = w
    y_ = y
    h_ = h
    return x_, y_, w_, h_


def VERTICAL_FLIP_BOX(data, img_size):
    hr, wr = img_size
    x, y, w, h = data
    x_ = x
    w_ = w
    y_ = hr - y - h
    h_ = h
    return x_, y_, w_, h_


def X_ROTATION_BOX(data, im_size, center, degree):
    M = cv2.getRotationMatrix2D(center, degree, 1)

    hr, wr = im_size
    x, y, w, h = data
    points = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]])
    ones = np.ones(shape=(len(points), 1))
    points_ones = np.hstack([points, ones])
    # transform points
    transformed_points = M.dot(points_ones.T).T
    x_points = []
    y_points = []

    for point in transformed_points:
        x, y = point
        if y >= hr:
            y = hr - 1
        elif y < 0:
            y = 0

        if x >= wr:
            x = wr - 1
        elif x < 0:
            x = 0
        x_points.append(x)
        y_points.append(y)

    x_ = int(min(x_points))
    y_ = int(min(y_points))
    w_ = int(max(x_points) - min(x_points))
    h_ = int(max(y_points) - min(y_points))

    return x_, y_, w_, h_


class ANNOTATE:
    X_ROTATION_BOX = 0
    VERTICAL_FLIP_BOX = 1
    HORIZONTAL_FLIP_BOX = 2
    ROTATE_180_BOX = 3
    ROTATE_90_COUNTERCLOCKWISE_BOX = 4
    ROTATE_90_CLOCKWISE_BOX = 5
    BLUR = 6
    BRIGHTNESS = 7
    CONTRAST = 8


FOLDER = r"C:\Users\Admin\Documents\pedestrian_data"

for image in [image for image in os.listdir(FOLDER) if image.endswith((".jpg", ".png", ".jpeg"))]:
    sub_images_extractor(os.path.join(FOLDER, image), (512,512), os.path.join(FOLDER, "test"))