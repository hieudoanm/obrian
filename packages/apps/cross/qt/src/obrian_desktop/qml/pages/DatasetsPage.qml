import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"
import "../components/datasets"

Item {
    id: page

    Flickable {
        anchors.fill: parent
        contentHeight: col.implicitHeight + 48
        clip: true

        ColumnLayout {
            id: col
            width: page.width - 48
            x: 24
            y: 24
            spacing: 16

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text {
                    text: "Datasets"
                    color: theme.text
                    font.pixelSize: 24
                    font.weight: Font.Bold
                    font.letterSpacing: -0.3
                }
                Text {
                    text: "Browse BIDS and plain folders; inspect NIfTI volumes slice by slice."
                    color: theme.text_secondary
                    font.pixelSize: 13
                }
            }

            RowLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 16
                Layout.minimumHeight: 420

                DatasetList {}

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 16
                    visible: datasetsCtl.detailVisible

                    ScanSummary {}
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 16
                        Layout.minimumHeight: 300
                        DatasetFiles { Layout.preferredWidth: Math.round((page.width - 48 - 300 - 32) * 0.42) }
                        VolumeViewer { Layout.fillWidth: true }
                    }
                }

                Item {
                    visible: !datasetsCtl.detailVisible
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    EmptyState {
                        anchors.centerIn: parent
                        width: parent.width
                        iconName: "datasets"
                        titleText: "Select a dataset"
                        messageText: "Choose a dataset on the left, or add a folder to get started."
                    }
                }
            }
        }
    }
}
