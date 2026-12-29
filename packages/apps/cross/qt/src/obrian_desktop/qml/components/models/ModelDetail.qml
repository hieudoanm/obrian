import QtQuick
import QtQuick.Layouts
import ".."
import "."

// Detail view for the Models page.
Item {
    id: root

    Flickable {
        anchors.fill: parent
        contentHeight: detailCol.implicitHeight + 48
        clip: true

        ColumnLayout {
            id: detailCol
            width: Math.min(root.width - 48, 860)
            x: (root.width - width) / 2
            y: 24
            spacing: 16

            DetailHeader {}
            InfoCards {}
            CompatCard {}

            Item { Layout.preferredHeight: 24 }
        }
    }
}
