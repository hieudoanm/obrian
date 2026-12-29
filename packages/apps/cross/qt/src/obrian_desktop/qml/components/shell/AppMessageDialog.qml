import QtQuick
import QtQuick.Controls

// Generic app message dialog — driven by app.messageRequested.
Dialog {
    id: msgDialog
    property string messageText: ""
    anchors.centerIn: parent
    modal: true
    standardButtons: Dialog.Ok
    background: Rectangle {
        radius: 10
        color: theme.surface
        border.color: theme.border
    }
    header: Text {
        text: msgDialog.title
        color: theme.text
        font.pixelSize: 15
        font.weight: Font.DemiBold
        padding: 16
    }
    contentItem: Text {
        text: msgDialog.messageText
        color: theme.text_secondary
        font.pixelSize: 13
        wrapMode: Text.WordWrap
        width: Math.min(420, msgDialog.parent ? msgDialog.parent.width - 80 : 420)
    }

    Connections {
        target: app
        function onMessageRequested(title, body) {
            msgDialog.title = title
            msgDialog.messageText = body
            msgDialog.open()
        }
        function onThemeChanged() {
            // Theme colors bind automatically via NOTIFY; nothing else needed.
        }
    }
}
