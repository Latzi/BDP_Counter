from PyQt5.Qt import *

from shared import Tools, Zone, ZONE_COLOR, ZERO_OPACITY, Enums


class XPainter(QWidget):

    def __init__(self):
        super().__init__()
        self.setGeometry(30, 30, 512, 512)
        self.begin = QPoint()
        self.end = QPoint()
        self.image = None
        self.pred_thickness = 4
        self.pred_label = True
        self.pen = Tools.Ellipse

        self.actual_button = None
        self.plc_signal_toggle = False

        self.detections = None
        if self.image:
            self.resize(self.image.width(), self.image.height())

    def one_sec_task(self):
        self.plc_signal_toggle = not self.plc_signal_toggle

    def setPredBoxParam(self, line_thick, label):
        self.pred_thickness = line_thick
        self.pred_label = label

    def setImage(self, img):
        self.image = img
        self.resize(self.image.width(), self.image.height())

    def setSignals(self, crossed_zone):
        self.crossed_zone_signal = crossed_zone

    def setDetections(self, detections):
        self.detections = detections

    def init_painter(self):
        self.image = None

    def setTool(self, tool):
        self.pen = tool

    def _draw_ellipse(self, parent, points):
        p1, p2 = points
        parent.drawEllipse(p1.x(), p1.y(), p2.x() - p1.x(), p2.y() - p1.y())

    def _draw_rectangle(self, parent, points):
        p1, p2 = points
        parent.drawRect(QRect(p1, p2))

    def draw(self, parent, points):
        if self.pen == Tools.Ellipse or self.pen == Tools.Eraser:
            self._draw_ellipse(parent, points)

        elif self.pen == Tools.Rectangle:
            self._draw_rectangle(parent, points)

    def _draw_text(self, painter, position, text):
        font_metric = QFontMetrics(painter.font())
        text_size = font_metric.size(Qt.TextSingleLine, text)
        text_spoint = QPoint(text_size.width(), text_size.height())
        position -= text_spoint /2
        painter.drawText(QRect(position, text_size), Qt.AlignCenter,
                         text)

    def paintEvent(self, event):
        qp = QPainter(self)

        # ------------------------------------------------------------------ #
        # 1) Background frame (live video or last still)                     #
        # ------------------------------------------------------------------ #
        if self.image:
            qp.drawPixmap(self.rect(), self.image)

            # ------------------------------------------------------------------ #
            # 2) Draw model detections                                           #
            # ------------------------------------------------------------------ #
            if self.detections:  # guard against None / {}
                for cls_name, samples in self.detections.items():
                    cls_lower = cls_name.lower()  # case-insensitive compare

                    for box, conf, good, size in samples:
                        # ----- basic geometry -----
                        p1 = QPoint(int(box[0]), int(box[1]))
                        p2 = QPoint(int(box[2]), int(box[3]))
                        text_pos = (p1 + p2) / 2

                        qp.setBrush(QBrush(
                            QColor(*ZONE_COLOR[Zone.NullZone], ZERO_OPACITY)))  # transparent fill

                        # ----- select pen colour -----
                        pen = QPen()
                        pen.setWidth(self.pred_thickness)

                        if 'tray' in cls_lower:  # *always* blue for trays
                            pen.setColor(Qt.blue)
                        else:  # pies / everything else
                            if good is not None:  # good=True → green, False → red
                                pen.setColor(Qt.green if good else Qt.red)
                            else:
                                pen.setColor(Qt.black)  # fallback

                        qp.setPen(pen)

                        # ----- draw rectangle -----
                        self.draw(qp, (p1, p2))

                        # ----- optional label (size) -----
                        if self.pred_label and (size is not None):
                            font = QFont()
                            font.setPointSize(24)
                            font.setBold(True)
                            qp.setFont(font)
                            qp.setPen(QPen(Qt.black))
                            self._draw_text(qp, text_pos, str(int(size)))

                # reset pen after drawing detections
                qp.setPen(QPen(QColor(0, 0, 0), 1))

        # ------------------------------------------------------------------ #
        # 3) Draw any interactive shape the user is creating                 #
        # ------------------------------------------------------------------ #
        self.draw(qp, [self.begin, self.end])

        # ------------------------------------------------------------------ #
        # 4) Fallback logo if no video frame                                 #
        # ------------------------------------------------------------------ #
        if not self.image:
            qp.drawPixmap(self.rect(), QPixmap(":/bk/bk/nine_brain.png"))

    def _rightToolSelected(self):
        return self.pen in [Tools.Ellipse, Tools.Rectangle, Tools.Eraser]

    def _draw_text_with_font(self, painter, position, text):
        init_font = painter.font()

        font = QFont()
        font.setWeight(400)
        font.setPointSize(20)
        font_metric = QFontMetrics(font)
        text_size = font_metric.size(Qt.TextSingleLine, text)
        painter.setFont(font)
        painter.drawText(QRect(position, text_size), Qt.AlignCenter,
                         text)
        painter.setFont(init_font)
