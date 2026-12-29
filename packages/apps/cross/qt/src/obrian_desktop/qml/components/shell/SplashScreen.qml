import QtQuick
import QtQuick.Controls
import ".."

// Startup splash — logo + busy indicator, or boot error with retry.
Rectangle {
    anchors.fill: parent
    visible: !app.ready
    color: theme.bg
    z: 100

    Column {
        anchors.centerIn: parent
        spacing: 18
        width: 320

        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            width: 72
            height: 72
            radius: 18
            color: Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.12)
            Icon {
                anchors.centerIn: parent
                name: "brain"
                iconSize: 36
                color: theme.accent
            }
        }
        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            text: "OBrian Desktop"
            color: theme.text
            font.pixelSize: 20
            font.weight: Font.Bold
            font.letterSpacing: -0.3
        }

        // Loading state
        Column {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: 12
            visible: app.bootError === ""
            BusyIndicator {
                anchors.horizontalCenter: parent.horizontalCenter
                running: true
                palette.dark: theme.accent
                implicitWidth: 28
                implicitHeight: 28
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: app.statusMessage
                color: theme.text_muted
                font.pixelSize: 12
            }
        }

        // Error state
        Column {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: 12
            visible: app.bootError !== ""
            Icon {
                anchors.horizontalCenter: parent.horizontalCenter
                name: "error"
                iconSize: 36
                color: theme.error
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: "Startup failed"
                color: theme.text
                font.pixelSize: 15
                font.weight: Font.DemiBold
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: app.bootError
                color: theme.text_muted
                font.pixelSize: 12
                wrapMode: Text.WordWrap
            }
            AppButton {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "Retry"
                iconName: "overview"
                onClicked: app.retryBootstrap()
            }
        }
    }
}
