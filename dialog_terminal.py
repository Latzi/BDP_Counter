from templates.dialog import Ui_Dialog as TerminalWidget
from PyQt5.Qt import *
from shared import AppData
import datetime


class LogClass:
    systemStatus = 1
    detectionStatus = 2
    trapError = 3
    emailStatus = 4
    hmiState = 5
    simulatorState = 6
    ioInterfaceState = 7
    cameraStatus = 8


class Terminal(QDialog, TerminalWidget):

    def __init__(self, parent=None):
        super(Terminal, self).__init__(parent)
        self.setupUi(self)
        icon = QIcon()
        icon.addPixmap(QPixmap(AppData.AppLogo), QIcon.Selected, QIcon.On)
        self.setWindowIcon(icon)
        self.setWindowTitle(AppData.AppTitle+" - TERMINAL")
        self.setWindowFlags(self.windowFlags() | Qt.CustomizeWindowHint)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowCloseButtonHint)

        self.searchField.textChanged.connect(self.search)
        self.searchButton.clicked.connect(self.search_next)

        self.HIGHLIGHT_COLOR = "lightBlue"
        self.text = ""
        self.debug_text.setReadOnly(True)
        self.isCaseSensitive.clearFocus()
        self.last_date = None
        self.last_pos = 0
        self._last_text = {}

    def _check_if_not_logged(self, text, text_class):
        if text_class in self._last_text.keys():
            if text != self._last_text[text_class]:
                self._last_text[text_class] = text
                return True
        else:
            self._last_text[text_class] = text
            return True

        return False

    def _search_flags(self):

        case_sensitive = QTextDocument.FindCaseSensitively if self.isCaseSensitive.isChecked() else 0
        whole_word = QTextDocument.FindWholeWords if self.isWholeWord.isChecked() else 0
        if case_sensitive != 0 and whole_word != 0:
            res = case_sensitive | whole_word
        elif case_sensitive != 0:
            res = case_sensitive
        elif whole_word != 0:
            res = whole_word
        else:
            res = None

        return res

    def log_data(self, text, text_class):
        if self._check_if_not_logged(text, text_class):
            now = datetime.datetime.now()
            _text = f"\n ----> DateTime : {now}\n" \
                    f"{text}\n"
            self.text = _text + self.text

            self.debug_text.setPlainText(self.text)
            self.last_date = now

    def search(self, text):
        self.debug_text.moveCursor(QTextCursor.Start)
        cursor = self.debug_text.textCursor()
        res = self._search_flags()
        if res is not None:
            cursor = self.debug_text.document().find(text, cursor, res)
        else:
            cursor = self.debug_text.document().find(text, cursor)

        if not cursor.isNull():
            self.last_pos = cursor.position()
            extra_selections = []
            selection = QTextEdit.ExtraSelection()
            selection.format.setBackground(QColor(self.HIGHLIGHT_COLOR))
            selection.cursor = cursor
            extra_selections.append(selection)
            self.debug_text.setTextCursor(cursor)
            self.debug_text.setExtraSelections(extra_selections)
            self.debug_text.ensureCursorVisible()
        else:
            self.last_pos = 0
            self.debug_text.setExtraSelections([])

    def search_next(self):
        cursor = self.debug_text.textCursor()
        cursor.setPosition(self.last_pos)
        res = self._search_flags()
        if res is not None:
            cursor = self.debug_text.document().find(self.searchField.text(), cursor, res)
        else:
            cursor = self.debug_text.document().find(self.searchField.text(), cursor)

        if not cursor.isNull():
            self.last_pos = cursor.position()
            extra_selections = []
            selection = QTextEdit.ExtraSelection()
            selection.format.setBackground(QColor(self.HIGHLIGHT_COLOR))
            selection.cursor = cursor
            extra_selections.append(selection)
            self.debug_text.setTextCursor(cursor)
            self.debug_text.setExtraSelections(extra_selections)
            self.debug_text.ensureCursorVisible()
        else:
            self.last_pos = 0


if __name__ == '__main__':
    app = QApplication([])
    software = Terminal()
    software.log_data("Alternatively, you can use the event.accept() "
                      "method to only accept the key press event if it's "
                      "not the return key, and in this way, the button "
                      "will not be clicked when the return key is pressed.")

    software.log_data("Alternatively, you can use the event.accept() method to only accept "
                      "the key press event if it's not the return key, and in this way, "
                      "the button will not be clicked when the return key is pressed.")
    software.show()
    app.exec()
