#!/usr/bin/env python3
# coding=utf-8

import os
import cv2
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from ultralytics import YOLO

class YoloNode(Node):
    def __init__(self):
        super().__init__('yolo_node')
        self.get_logger().info('YOLO Node が起動しました！')

        # 1. パッケージ内の models フォルダから .pt ファイルのパスを取得
        try:
            package_share_dir = get_package_share_directory('yolo_pkg')
            model_path = os.path.join(package_share_dir, 'models', 'best.pt')
            self.get_logger().info(f'モデルを読み込み中: {model_path}')
            
            # YOLOモデルのロード
            self.model = YOLO(model_path)
        except Exception as e:
            self.get_logger().error(f'モデル読み込みエラー: {e}')
            self.get_logger().warn('⚠️ パスが見つからないため、公式の yolov8n.pt を自動ダウンロードして試行します。')
            self.model = YOLO('yolov8n.pt')

        # 2. カメラ初期化
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.get_logger().error('カメラのオープンに失敗しました (/dev/video0)')
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # 3. 推論実行ループ用タイマー (~30fps)
        self.timer = self.create_timer(0.033, self.process_frame)

    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        # --- YOLO 推論の実行 ---
        # conf: 検出の信頼度閾値 (例: 0.5 = 50%以上で検出)
        results = self.model(frame, conf=0.5, verbose=False)

        # 検出結果（バウンディングボックス）を描画した画像を取得
        annotated_frame = results[0].plot()

        # 検出されたオブジェクト情報をログに表示（例）
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            class_name = self.model.names[class_id]
            confidence = float(box.conf[0])
            # バウンディングボックス座標 [xmin, ymin, xmax, ymax]
            xyxy = box.xyxy[0].tolist()
            
            # 中心座標の計算 (アームで掴む位置の計算などに利用可能)
            center_x = (xyxy[0] + xyxy[2]) / 2.0
            center_y = (xyxy[1] + xyxy[3]) / 2.0

            # self.get_logger().info(f'検出: {class_name} ({confidence*100:.1f}%) 中心: ({center_x:.0f}, {center_y:.0f})')

        # ウィンドウ描画
        cv2.imshow("YOLO Detection Stream", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.shutdown()

    def destroy_node(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = YoloNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()