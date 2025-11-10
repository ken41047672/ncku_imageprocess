import sys
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QPushButton, QLabel, QGridLayout, QVBoxLayout,
    QSizePolicy
)
import cv2
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtCore import Qt
import math

from imgProc import *

class ImageProcessingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MainWindow")
        self.setGeometry(100, 100, 800, 600) 

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QGridLayout(self.central_widget)

        self.create_button_panel()
        self.create_image_display_panel()

        self.main_layout.addLayout(self.button_layout, 0, 0)
        self.main_layout.addLayout(self.display_layout, 0, 1)

        self.main_layout.setColumnStretch(0, 1)
        self.main_layout.setColumnStretch(1, 3)

    def create_button_panel(self):
        self.button_layout = QVBoxLayout()
        self.button_layout.setAlignment(Qt.AlignTop)

        button_texts = ["Load Image", "Smooth Filter", "Sharp", "Gaussian", "Lower-pass"]
        button_func = {
            "Load Image": self.load_image_clicked,
            "Smooth Filter": lambda: self.process_image("Smooth Filter"),
            "Sharp": lambda: self.process_image("Sharp"),
            "Gaussian": lambda: self.process_image("Gaussian"),
            "Lower-pass": lambda: self.process_image("Lower-pass")
        }
        self.buttons = {}

        for text in button_texts:
            btn = QPushButton(text)
            btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Minimum)
            btn.clicked.connect(button_func[text])
            self.button_layout.addWidget(btn)
            self.buttons[text] = btn

    def create_image_display_panel(self):
        self.display_layout = QGridLayout()
        self.display_layout.setSpacing(10)

        self.text_labels = {}
        self.image_display = {}
        positions = [
            (0, 0, 0),
            (0, 1, 1),
            (1, 0, 2),
            (1, 1, 3)
        ]

        for row, col, index in positions:
            vbox = QVBoxLayout()
            vbox.setAlignment(Qt.AlignCenter)
            
            image_label = QLabel("Placeholder")
            image_label.setFixedSize(320, 320) 
            image_label.setStyleSheet("border: 1px solid black;")
            image_label.setAlignment(Qt.AlignCenter)
            self.image_display[index] = image_label
            
            text_label = QLabel(str(index)) 
            text_label.setFont(QFont("Arial", 12))

            self.text_labels[index] = text_label

            vbox.addWidget(image_label)
            vbox.addWidget(text_label)
            
            self.display_layout.addLayout(vbox, row, col)

    def convert_cv_to_qpixmap(self, cv_image):
        if len(cv_image.shape) == 3:
            height, width, _ = cv_image.shape
            bytes_per_line = 3 * width
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            
            qimage = QImage(
                rgb_image.data, 
                width, 
                height, 
                bytes_per_line, 
                QImage.Format_RGB888
            )
            
            
        elif len(cv_image.shape) == 2:
            height, width = cv_image.shape
            bytes_per_line = 1 * width
            qimage = QImage(
                cv_image.data, 
                width, 
                height, 
                bytes_per_line, 
                QImage.Format_Grayscale8 
            )
        return QPixmap.fromImage(qimage)
    
    def load_image_clicked(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, 
            "", 
            "", 
            "(*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        if not filepath:
            return

        img = cv2.imread(filepath)
        if img is None:
            QMessageBox.warning(self, "Load Image", "Cannot load the selected image.")
            return

        self.original_image_cv = img

        self.init_image()

    def init_image(self):
        self.ui_img_display(self.original_image_cv, 0, "Original Image")
        self.ui_img_display(self.original_image_cv, 1, "Original Image", clear = True)
        self.ui_img_display(self.original_image_cv, 2, "Original Image", clear = True)
        self.ui_img_display(self.original_image_cv, 3, "Original Image", clear = True)

    def process_image(self, operation):
        
        self.init_image()
        if operation == "Smooth Filter":

            avg_result = average_filter(self.original_image_cv.copy())
            self.ui_img_display(avg_result, 1, "1(a) Average Filter")

            med_result = median_filter(self.original_image_cv.copy())
            self.ui_img_display(med_result, 2, "1(a) Median Filter")

            fourier_result = fft_filter(self.original_image_cv.copy())
            self.ui_img_display(fourier_result, 3, "1(b) Fourier Lowpass")

        if operation == "Sharp":

            sobel_result = sobel_sharp(self.original_image_cv.copy())
            self.ui_img_display(sobel_result, 2, "2(a) Sobel Filter")

            fourier_result = fft_sharp(self.original_image_cv.copy())
            self.ui_img_display(fourier_result, 3, "2(b) Fourier Transform")

        if operation == "Gaussian":

            gaussian_result = gaussian_filter(self.original_image_cv.copy())
            self.ui_img_display(gaussian_result, 1, "Result")

        if operation == "Lower-pass":

            fourier_gaussian_result = fft_lowpass_filter(self.original_image_cv.copy())
            self.ui_img_display(fourier_gaussian_result, 1, "Result")

    def ui_img_display(self, img, index, text,  clear = False):

        target_label_image = self.image_display[index]
        target_label_text = self.text_labels[index]

        if clear:
            target_label_image.clear()
            target_label_text.setText("") 
            return
            
        pixmap = self.convert_cv_to_qpixmap(img)
        
        scaled_pixmap = pixmap.scaled(
            target_label_image.size(), 
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        target_label_image.setPixmap(scaled_pixmap)
        
        target_label_text.setText(text)



if __name__ == '__main__':
    if not QApplication.instance():
        app = QApplication(sys.argv)
    else:
        app = QApplication.instance()
        
    main_window = ImageProcessingApp()
    main_window.show()
    sys.exit(app.exec_())