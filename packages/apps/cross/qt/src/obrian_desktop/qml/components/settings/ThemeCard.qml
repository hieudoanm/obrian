import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import ".."

// General section: theme picker.
Card {
    id: root
    Layout.fillWidth: true
    Layout.preferredHeight: themeRow.implicitHeight + 24

    RowLayout {
        id: themeRow
        anchors.fill: parent
        anchors.margins: 14
        spacing: 16
        Text { text: "Theme"; color: theme.text; font.pixelSize: 13; Layout.preferredWidth: 160 }
        ComboBox {
            Layout.fillWidth: true
            model: ["light", "system", "dark"]
            currentIndex: Math.max(0, ["light", "system", "dark"].indexOf(settingsCtl.theme))
            onActivated: function(index) { settingsCtl.setTheme(currentText) }
            contentItem: Text {
                text: parent.displayText
                color: theme.text
                font.pixelSize: 13
                verticalAlignment: Text.AlignVCenter
                leftPadding: 10
            }
            background: Rectangle {
                radius: 7
                color: theme.bg
                border.color: theme.border
            }
        }
    }
}
