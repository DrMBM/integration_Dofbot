#!/usr/bin/env python3
# coding=utf-8

import sys
import select
import termios
import tty
import rclpy
from rclpy.node import Node
import numpy as np
import ikpy.chain
import ikpy.link
from scipy.spatial.transform import Rotation as R

# アーム制御用ライブラリの読み込み
try:
    from move_arm_pkg.Arm_Lib import Arm_Device
except ImportError:
    from Arm_Lib import Arm_Device


class IKPyTeleopNode(Node):
    def __init__(self):
        super().__init__('move_arm_node')
        self.get_logger().info('move_arm_node が起動しました！')

        # 1. アーム初期化
        self.arm = Arm_Device()

        # 2. IKPY チェーン構造の定義
        self.dofbot_chain = ikpy.chain.Chain(links=[
            ikpy.link.OriginLink(), 
            ikpy.link.URDFLink(name="id1_base_turn",   origin_translation=np.array([0.0, 0.0, 0.0675]), origin_orientation=np.array([0.0, 0.0, 0.0]), rotation=np.array([0.0, 0.0, 1.0]), bounds=(np.radians(-90), np.radians(90))),
            ikpy.link.URDFLink(name="id2_shoulder",    origin_translation=np.array([0.0, 0.0, 0.040]),  origin_orientation=np.array([0.0, 0.0, 0.0]), rotation=np.array([0.0, 1.0, 0.0]), bounds=(np.radians(-90), np.radians(90))),
            ikpy.link.URDFLink(name="id3_elbow",       origin_translation=np.array([0.0, 0.0, 0.08285]), origin_orientation=np.array([0.0, 0.0, 0.0]), rotation=np.array([0.0, 1.0, 0.0]), bounds=(np.radians(-90), np.radians(90))),
            ikpy.link.URDFLink(name="id4_wrist_pitch", origin_translation=np.array([0.0, 0.0, 0.08285]), origin_orientation=np.array([0.0, 0.0, 0.0]), rotation=np.array([0.0, 1.0, 0.0]), bounds=(np.radians(-90), np.radians(90))),
            ikpy.link.URDFLink(name="id5_wrist_roll",  origin_translation=np.array([0.0, 0.0, 0.07905]), origin_orientation=np.array([0.0, 0.0, 0.0]), rotation=np.array([0.0, 0.0, 1.0]), bounds=(np.radians(-90), np.radians(90))),
            ikpy.link.URDFLink(name="gripper_tip",     origin_translation=np.array([0.0, 0.0, 0.1203]),  origin_orientation=np.array([0.0, 0.0, 0.0]), rotation=np.array([0.0, 0.0, 0.0]), bounds=(0, 0))
        ], active_links_mask=[False, True, True, True, True, True, False])

        # 3. パラメータ & 変数初期化
        self.init_x = -0.20   
        self.init_y = 0.0    
        self.init_z = 0.25   

        # self.STEP = 0.01
        self.DURATION = 500 # ms

        # セーフティボックス定義
        self.LIMIT_X_MIN, self.LIMIT_X_MAX = -0.10, -0.20
        self.LIMIT_Y_MIN, self.LIMIT_Y_MAX = -0.30, 0.30
        self.LIMIT_Z_MIN, self.LIMIT_Z_MAX = 0.08, 0.35   
        
        #探索範囲について
        self.min_rage_x,self.max_rage_x =  -0.25,-0.15
        self.min_rage_y,self.max_rage_y = -0.25, 0.25
        self.rage_z = 0.15
        width = 0.05
        hight = 0.05
        self.path = []
        
        x = self.min_rage_x
        while x <= self.max_rage_x:
            y = self.min_rage_y
            while y <= self.max_rage_y:
                self.path.append((x, y, self.rage_z))
                y += width
            x += hight
        self.counter = 0

        self.computed_angles = [0.0] * len(self.dofbot_chain.links)
        self.last_servo_angles = [90.0, 90.0, 90.0, 90.0, 90.0]
        self.prev_servo_angles = [90.0, 90.0, 90.0, 90.0, 90.0]

        # 4. 初期位置へアームを移動
        self.init_arm_position()

        # 5. キー入力監視用タイマー（0.05秒間隔で標準入力をチェック）
        self.timer = self.create_timer(3.0, self.move_arm)

    def cal_servo_angles(self, x, y, z, base_angles=None):
        target_position = np.array([x, y, z])
        target_orientation = np.array([
            [-1.0,  0.0,  0.0],
            [ 0.0,  1.0,  0.0],
            [ 0.0,  0.0, -1.0]
        ])
        target_frame = np.eye(4)
        target_frame[:3, :3] = target_orientation
        target_frame[:3, 3] = target_position
        
        start_angles = base_angles if base_angles is not None else self.computed_angles
        self.computed_angles = self.dofbot_chain.inverse_kinematics_frame(target_frame, initial_position=start_angles)
        
        target_angles = {} 
        for i, angle_rad in enumerate(self.computed_angles[1:6]):
            target_angles[i+1] = round(90.0 + np.degrees(angle_rad), 1)
        return target_angles

    def init_arm_position(self):
        # try:
        #     initial_angles = self.cal_servo_angles(self.init_x, self.init_y, self.init_z, base_angles=[0.0]*7)
        #     self.last_servo_angles = [initial_angles[1], initial_angles[2], initial_angles[3], initial_angles[4], initial_angles[5]]
        #     self.prev_servo_angles = list(self.last_servo_angles)
            
        #     self.arm.Arm_serial_servo_write6(
        #         self.last_servo_angles[0], self.last_servo_angles[1], self.last_servo_angles[2], 
        #         self.last_servo_angles[3], self.last_servo_angles[4], 90, 1500
        #     )
        #     self.get_logger().info('初期位置への初期化が完了しました。')
        # except Exception as e:
        #     self.get_logger().error(f'初期移動エラー: {e}')
        
        self.arm.Arm_serial_servo_write6(
                90, 90, 90, 
                90, 90, 90, self.DURATION
            )
            
    def move_arm(self):
        if self.counter >= len(self.path):
            self.get_logger().info('ラスタスキャンの終了')
            return
        next_x, next_y, next_z = self.path[self.counter]
        
        # if key == 'w':   next_x += self.STEP  
        # elif key == 's': next_x -= self.STEP  
        # elif key == 'a': next_y -= self.STEP  
        # elif key == 'd': next_y += self.STEP  
        # elif key == 'r': next_z += self.STEP  
        # elif key == 'f': next_z -= self.STEP  
        # else:
        #     return

        next_x = np.clip(next_x, self.LIMIT_X_MIN, self.LIMIT_X_MAX)
        next_y = np.clip(next_y, self.LIMIT_Y_MIN, self.LIMIT_Y_MAX)
        next_z = np.clip(next_z, self.LIMIT_Z_MIN, self.LIMIT_Z_MAX)

        try:
            old_computed_angles = np.copy(self.computed_angles)
            
            target_position = np.array([next_x, next_y, next_z])
            # target_orientation = np.array([
            #     [-1.0,  0.0,  0.0],
            #     [ 0.0,  1.0,  0.0],
            #     [ 0.0,  0.0, -1.0]
            # ])
            r = R.from_euler('y', 45, degrees=True)
            rotation_matrix = r.as_matrix() # 3x3 の回転行列を取得
            target_frame = np.eye(4)
            target_frame[:3, :3] = rotation_matrix
            target_frame[:3, 3] = target_position
            
            self.computed_angles = self.dofbot_chain.inverse_kinematics_frame(target_frame, initial_position=old_computed_angles)
            target_position = np.array([next_x, next_y, next_z])
            self.computed_angles = self.dofbot_chain.inverse_kinematics(
                target_position=target_position, 
                initial_position=old_computed_angles
            )
            # 順運動学（FK）で検証
            real_frame = self.dofbot_chain.forward_kinematics(self.computed_angles)
            real_position = real_frame[:3, 3]
            distance_error = np.linalg.norm(real_position - target_position)
            
            new_angles = [90.0 + np.degrees(ang) for ang in self.computed_angles[1:6]]
            MAX_JUMP = 30.0
            jump_ok = all(abs(new_angles[i] - self.last_servo_angles[i]) <= MAX_JUMP for i in range(5))
            
            # if distance_error < 0.015 and jump_ok:
            self.target_x, self.target_y, self.target_z = next_x, next_y, next_z
            
            self.prev_servo_angles = list(self.last_servo_angles)
            self.last_servo_angles = new_angles
            
            self.get_logger().info(f'位置 ➔ X:{self.target_x*100:.1f}cm, Y:{self.target_y*100:.1f}cm, Z:{self.target_z*100:.1f}cm')
            self.get_logger().info(f'角度 ➔ ID1~5: {[round(a, 1) for a in self.last_servo_angles]}')
            
            self.arm.Arm_serial_servo_write6(
                int(self.last_servo_angles[0]), int(self.last_servo_angles[1]), int(self.last_servo_angles[2]), 
                int(self.last_servo_angles[3]), 90, 90, self.DURATION
            )
            # else:
            #     self.computed_angles = old_computed_angles 
            #     self.get_logger().warn('🛑 [境界線/制限値] 危険検知のため移動をキャンセルしました。')

        except Exception as e:
            self.get_logger().error(f'計算エラー: {e}')
        
        self.counter +=1


#     def process_key_command(self, key):
#         next_x, next_y, next_z = self.target_x, self.target_y, self.target_z
        
#         if key == 'w':   next_x += self.STEP  
#         elif key == 's': next_x -= self.STEP  
#         elif key == 'a': next_y -= self.STEP  
#         elif key == 'd': next_y += self.STEP  
#         elif key == 'r': next_z += self.STEP  
#         elif key == 'f': next_z -= self.STEP  
#         else:
#             return

#         next_x = np.clip(next_x, self.LIMIT_X_MIN, self.LIMIT_X_MAX)
#         next_y = np.clip(next_y, self.LIMIT_Y_MIN, self.LIMIT_Y_MAX)
#         next_z = np.clip(next_z, self.LIMIT_Z_MIN, self.LIMIT_Z_MAX)

#         try:
#             old_computed_angles = np.copy(self.computed_angles)
            
#             target_position = np.array([next_x, next_y, next_z])
#             target_orientation = np.array([
#                 [-1.0,  0.0,  0.0],
#                 [ 0.0,  1.0,  0.0],
#                 [ 0.0,  0.0, -1.0]
#             ])
#             target_frame = np.eye(4)
#             target_frame[:3, :3] = target_orientation
#             target_frame[:3, 3] = target_position
            
#             self.computed_angles = self.dofbot_chain.inverse_kinematics_frame(target_frame, initial_position=old_computed_angles)
            
#             # 順運動学（FK）で検証
#             real_frame = self.dofbot_chain.forward_kinematics(self.computed_angles)
#             real_position = real_frame[:3, 3]
#             distance_error = np.linalg.norm(real_position - target_position)
            
#             new_angles = [90.0 + np.degrees(ang) for ang in self.computed_angles[1:6]]
#             MAX_JUMP = 30.0
#             jump_ok = all(abs(new_angles[i] - self.last_servo_angles[i]) <= MAX_JUMP for i in range(5))
            
#             if distance_error < 0.015 and jump_ok:
#                 self.target_x, self.target_y, self.target_z = next_x, next_y, next_z
                
#                 self.prev_servo_angles = list(self.last_servo_angles)
#                 self.last_servo_angles = new_angles
                
#                 self.get_logger().info(f'位置 ➔ X:{self.target_x*100:.1f}cm, Y:{self.target_y*100:.1f}cm, Z:{self.target_z*100:.1f}cm')
#                 self.get_logger().info(f'角度 ➔ ID1~5: {[round(a, 1) for a in self.last_servo_angles]}')
                
#                 self.arm.Arm_serial_servo_write6(
#                     self.last_servo_angles[0], self.last_servo_angles[1], self.last_servo_angles[2], 
#                     self.last_servo_angles[3], self.last_servo_angles[4], 90, self.DURATION
#                 )
#             else:
#                 self.computed_angles = old_computed_angles 
#                 self.get_logger().warn('🛑 [境界線/制限値] 危険検知のため移動をキャンセルしました。')

#         except Exception as e:
#             self.get_logger().error(f'計算エラー: {e}')

#     def keyboard_loop(self):
#         # 標準入力から非ブロックで1文字読み取る
#         if select.select([sys.stdin], [], [], 0)[0] == [sys.stdin]:
#             key = sys.stdin.read(1).lower()
#             if key == 'q':
#                 self.get_logger().info('【Q】キーが押されました。ノードを終了します。')
#                 rclpy.shutdown()
#             else:
#                 self.process_key_command(key)


# def getKey(settings):
#     # ターミナルを raw モード（Enter不要で1文字取得）に設定
#     tty.setraw(sys.stdin.fileno())
#     select.select([sys.stdin], [], [], 0)
#     key = sys.stdin.read(1)
#     termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
#     return key


def main(args=None):
    # ターミナルの元の設定を保存（終了時に復元するため）
    # settings = termios.tcgetattr(sys.stdin)
    # print(USAGE_MSG)
    
    rclpy.init(args=args)
    node = IKPyTeleopNode()
    
    try:
        # ターミナルを raw モードに切り替えて Enter 不要にする
        # tty.setraw(sys.stdin.fileno())
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # ターミナル設定を元に戻す
        # termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()