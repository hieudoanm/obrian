import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import Qt.labs.platform as Labs
import "../components"
import "../components/recordings"
import "../components/recordings/tabs"

Item {
    id: page

    property string tabKey: "overview"

    // -- browse view ---------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !recordingsDetail.detailVisible

        DropArea {
            id: dropArea
            anchors.fill: parent
            onEntered: function(drag) {
                if (drag.hasUrls) drag.accepted = true
            }
            onDropped: function(drop) {
                var paths = []
                for (var i = 0; i < drop.urls.length; i++) {
                    var u = drop.urls[i]
                    if (u.scheme === "file") paths.push(decodeURIComponent(u.path))
                }
                if (paths.length) recordingsTransfer.importPaths(paths)
            }
            Rectangle {
                anchors.fill: parent
                visible: dropArea.containsDrag
                color: Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.08)
                border.color: theme.accent
                border.width: 2
                radius: 12
                Text {
                    anchors.centerIn: parent
                    text: "Drop recordings to import"
                    color: theme.accent
                    font.pixelSize: 16
                    font.weight: Font.DemiBold
                }
            }
        }

        Flickable {
            anchors.fill: parent
            contentHeight: browseCol.implicitHeight + 48
            clip: true

            ColumnLayout {
                id: browseCol
                width: page.width - 48
                x: 24
                y: 24
                spacing: 14

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 24
                    ColumnLayout {
                        spacing: 4
                        Layout.fillWidth: true
                        Text {
                            text: "Recordings"
                            color: theme.text
                            font.pixelSize: 24
                            font.weight: Font.Bold
                            font.letterSpacing: -0.3
                        }
                        Text {
                            Layout.fillWidth: true
                            text: "Neural recordings in your local library. Drag & drop files to import."
                            color: theme.text_secondary
                            font.pixelSize: 13
                            elide: Text.ElideRight
                        }
                    }
                    Row {
                        spacing: 8
                        AppButton {
                            text: page.width > 640 ? "Import" : ""
                            iconName: "recordings"
                            ToolTip.visible: hovered && page.width <= 640
                            ToolTip.text: "Import recording…"
                            ToolTip.delay: 300
                            onClicked: recordingsTransfer.requestImport()
                        }
                        AppButton {
                            text: page.width > 640 ? "Import files…" : ""
                            iconName: "models"
                            kind: "ghost"
                            ToolTip.visible: hovered && page.width <= 640
                            ToolTip.text: "Import multiple files"
                            ToolTip.delay: 300
                            onClicked: recDialogs.openMultiImport()
                        }
                        AppButton {
                            text: page.width > 640 ? "Refresh" : ""
                            iconName: "overview"
                            kind: "ghost"
                            ToolTip.visible: hovered && page.width <= 640
                            ToolTip.text: "Refresh"
                            ToolTip.delay: 300
                            onClicked: recordingsLibrary.refresh()
                        }
                    }
                }

                LibraryToolbar { Layout.fillWidth: true }
                LibraryGrid { Layout.fillWidth: true; viewportWidth: page.width }

                Item { Layout.preferredHeight: 24 }
            }
        }
    }

    // -- detail view ------------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: recordingsDetail.detailVisible

        Flickable {
            anchors.fill: parent
            contentHeight: detailCol.implicitHeight + 48
            clip: true

            ColumnLayout {
                id: detailCol
                width: page.width - 48
                x: 24
                y: 24
                spacing: 12

                DetailHeader { Layout.fillWidth: true }
                TabBar {
                    current: page.tabKey
                    onTabPicked: function(key) { page.tabKey = key }
                }

                OverviewTab { visible: page.tabKey === "overview" }
                ChannelsTab { visible: page.tabKey === "channels" }
                SignalTab { visible: page.tabKey === "signal" }
                EventsTab { visible: page.tabKey === "events" }
                SpatialTab { visible: page.tabKey === "spatial" }
                MetadataTab { visible: page.tabKey === "metadata" }
                CompareTab { visible: page.tabKey === "compare" }
            }
        }
    }

    RecordingsDialogs { id: recDialogs; anchors.fill: parent }
}
