import QtQuick
import QtQuick.Layouts
import ".."

// Detail header: back link, badge, name, description, lifecycle buttons.
ColumnLayout {
    id: root
    spacing: 16
    Layout.fillWidth: true

    RowLayout {
        Layout.fillWidth: true
        spacing: 10
        Item {
            Layout.preferredWidth: 110
            Layout.preferredHeight: 32
            Row {
                anchors.verticalCenter: parent.verticalCenter
                spacing: 4
                Icon { name: "chevron-left"; iconSize: 15; color: theme.accent }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Models"
                    color: theme.accent
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                }
            }
            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: modelsCtl.closeDetail()
            }
        }
        Item { Layout.fillWidth: true }
        Badge { text: modelsCtl.detail.badgeText; kind: modelsCtl.detail.badgeKind }
    }

    Text {
        text: modelsCtl.detail.name
        color: theme.text
        font.pixelSize: 26
        font.weight: Font.Bold
    }
    Text {
        text: modelsCtl.detail.description
        color: theme.text_secondary
        font.pixelSize: 13
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
        visible: modelsCtl.detail.description !== ""
    }

    // Lifecycle buttons
    RowLayout {
        spacing: 10
        AppButton {
            text: modelsCtl.detail.installText
            iconName: "models"
            enabled: modelsCtl.detail.installEnabled
            onClicked: modelsCtl.install()
        }
        AppButton {
            text: modelsCtl.detail.loadText
            iconName: "experiments"
            kind: "ghost"
            enabled: modelsCtl.detail.loadEnabled
            onClicked: modelsCtl.loadToggle()
        }
        AppButton {
            text: "Remove"
            kind: "danger"
            enabled: modelsCtl.detail.removeEnabled
            onClicked: modelsCtl.requestRemove()
        }
        Text {
            visible: modelsCtl.detail.statusLabel !== ""
            text: modelsCtl.detail.statusLabel
            color: theme.text_muted
            font.pixelSize: 12
        }
    }
}
