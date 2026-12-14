import QtQuick
import ".."

// Section heading used on the Settings page.
Text {
    property string sectionText: ""
    text: sectionText
    color: theme.text
    font.pixelSize: 16
    font.weight: Font.DemiBold
    topPadding: 4
}
