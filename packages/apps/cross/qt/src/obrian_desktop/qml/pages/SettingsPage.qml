import QtQuick
import QtQuick.Layouts
import "../components"
import "../components/settings"

Item {
    id: page

    Flickable {
        anchors.fill: parent
        contentHeight: col.implicitHeight + 48
        clip: true

        ColumnLayout {
            id: col
            width: Math.min(page.width - 48, 640)
            x: (page.width - width) / 2
            y: 24
            spacing: 20

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text {
                    text: "Settings"
                    color: theme.text
                    font.pixelSize: 24
                    font.weight: Font.Bold
                    font.letterSpacing: -0.3
                }
                Text {
                    text: "Application preferences."
                    color: theme.text_secondary
                    font.pixelSize: 13
                }
            }

            SectionTitle { sectionText: "General" }
            ThemeCard {}

            SectionTitle { sectionText: "Runtime" }
            RuntimeCard {}

            SectionTitle { sectionText: "Storage" }
            StorageCard {}

            SectionTitle { sectionText: "About" }
            AboutCard {}

            Item { Layout.fillHeight: true }

            RowLayout {
                Layout.fillWidth: true
                AppButton {
                    text: "Save"
                    onClicked: settingsCtl.save()
                }
            }

            Item { Layout.preferredHeight: 24 }
        }
    }
}
