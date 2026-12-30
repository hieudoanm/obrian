import QtQuick
import QtQuick.Layouts
import Qt.labs.platform as Labs
import "../../components"

// User-probe panel — pick a labels CSV, sweep selected models, get the
// ranked leaderboard. One model is just a sweep of size one.
Card {
    id: card
    Layout.fillWidth: true
    implicitHeight: contentCol.implicitHeight + 28

    ColumnLayout {
        id: contentCol
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Probe on your data"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            AppButton {
                text: "Choose CSV…"
                kind: "ghost"
                enabled: !benchCtl.probeBusy
                onClicked: csvDialog.open()
            }
        }

        Text {
            text: "Frozen-embedding probe (logistic regression) on rows from a labels CSV — same data and splits for every selected model. Errored models stay visible with their reason."
            color: theme.text_secondary
            font.pixelSize: 10
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Text {
                text: benchCtl.probeCsv.length > 0
                      ? benchCtl.probeCsv.split("/").pop() + " — " + benchCtl.probeRowCount + " rows"
                      : "no CSV picked"
                color: benchCtl.probeCsv.length > 0 ? theme.text : theme.text_muted
                font.pixelSize: 11
                elide: Text.ElideMiddle
                Layout.fillWidth: true
            }
            AppButton {
                text: benchCtl.probeBusy ? "Probing…" : "Run sweep"
                kind: "primary"
                enabled: !benchCtl.probeBusy && benchCtl.probeRowCount > 0
                onClicked: benchCtl.startProbeSweep()
            }
        }

        Text {
            visible: benchCtl.probeError.length > 0
            text: benchCtl.probeError
            color: theme.error
            font.pixelSize: 10
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }
    }

    Labs.FileDialog {
        id: csvDialog
        title: "Choose labels CSV"
        nameFilters: ["CSV files (*.csv)"]
        onAccepted: benchCtl.pickProbeCsv(selectedFile)
    }
}
