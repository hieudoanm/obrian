import QtQuick
import QtQuick.Layouts
import ".."

// Model metadata grid + declared input contract card.
ColumnLayout {
    id: root
    spacing: 16
    Layout.fillWidth: true

    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 24
        rowSpacing: 12
        Repeater {
            model: [
                { k: "Capabilities", v: modelsCtl.detail.capabilities },
                { k: "Modalities", v: modelsCtl.detail.modalities },
                { k: "Published modalities", v: modelsCtl.detail.publishedModalities },
                { k: "Devices", v: modelsCtl.detail.devices },
                { k: "Provider", v: modelsCtl.detail.provider },
                { k: "Repository", v: modelsCtl.detail.repository },
                { k: "License", v: modelsCtl.detail.license }
            ]
            delegate: ColumnLayout {
                spacing: 3
                Layout.fillWidth: true
                visible: modelData.v !== "" && modelData.v !== undefined
                Text { text: modelData.k; color: theme.text_muted; font.pixelSize: 11; font.weight: Font.DemiBold; Layout.fillWidth: true }
                Text { text: modelData.v; color: theme.text; font.pixelSize: 13; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            }
        }
    }

    // Input contract
    Card {
        Layout.fillWidth: true
        Layout.preferredHeight: inputCol.implicitHeight + 24
        ColumnLayout {
            id: inputCol
            anchors.fill: parent
            anchors.margins: 14
            spacing: 6
            Text { text: "Input contract"; color: theme.text; font.pixelSize: 14; font.weight: Font.DemiBold }
            Repeater {
                model: modelsCtl.detail.inputRows
                delegate: Text {
                    text: "• " + modelData
                    color: theme.text_secondary
                    font.pixelSize: 12
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }
            }
        }
    }
}
