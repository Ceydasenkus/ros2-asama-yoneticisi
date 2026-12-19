"""
Aşama Yöneticisi - turtlesim provası
====================================

/asama_no topic'inden gelen sayıya göre kaplumbağayı yönetir:
  1 -> kare çizer
  2 -> daire çizer
  3 -> (HEDEF_X, HEDEF_Y) noktasına gidip durur
  diğer -> yerinde bekler

GENEL MANTIK:
  - Callback'ler (mesaj gelince çağrılan fonksiyonlar) sadece veriyi kaydeder.
  - Asıl iş, saniyede 20 kez çalışan zamanlayıcıdaki dongu() fonksiyonunda
    yapılır. Buna "durum makinesi" (state machine) denir.
  - Böylece node hiç bloklanmaz (donmaz); kaplumbağa kare çizerken bile
    yeni bir aşama numarası gelirse anında fark edilir.

KULLANILAN TOPIC'LER:
  /asama_no        (std_msgs/Int32)       -> dinliyoruz: hangi aşama?
  /turtle1/pose    (turtlesim/Pose)       -> dinliyoruz: kaplumbağa nerede?
  /turtle1/cmd_vel (geometry_msgs/Twist)  -> yayınlıyoruz: hız komutu
"""

# ----------------------------------------------------------------------
# KÜTÜPHANELER
# ----------------------------------------------------------------------
import math  # sin, cos, atan2, hypot, pi gibi matematik fonksiyonları için

import rclpy                                   # ROS 2'nin Python kütüphanesi
from rclpy.node import Node                    # Kendi node'umuzu bu sınıftan türeteceğiz
from rclpy.executors import ExternalShutdownException  # Ctrl+C ile kapanışta çıkan hata türü
from std_msgs.msg import Int32                 # /asama_no mesaj tipi: içinde tek bir tamsayı (data) var
from geometry_msgs.msg import Twist            # Hız mesajı: linear (ileri) ve angular (dönme) hızları
from turtlesim.msg import Pose                 # Kaplumbağanın konumu: x, y, theta (baktığı açı)


# ----------------------------------------------------------------------
# YARDIMCI FONKSİYON
# ----------------------------------------------------------------------
def aci_farki(a, b):
    """
    a - b açı farkını -pi..+pi aralığına getirir.

    Neden gerekli? Açılar döngüseldir. Örneğin 350° ile 10° arasındaki gerçek
    fark 20°'dir ama düz çıkarma yapınca 340° çıkar. sin/cos'a çevirip
    atan2 ile geri almak bu sorunu çözer ve her zaman en kısa farkı verir.
    (turtlesim açıları radyan cinsinden tutar: pi radyan = 180°)
    """
    return math.atan2(math.sin(a - b), math.cos(a - b))


# ----------------------------------------------------------------------
# NODE SINIFI
# ----------------------------------------------------------------------
class AsamaYoneticisi(Node):
    """Aşama numarasına göre kaplumbağayı yöneten ROS 2 node'u."""

    def __init__(self):
        # Node'u 'asama_yoneticisi' adıyla başlat (ros2 node list'te bu ad görünür)
        super().__init__('asama_yoneticisi')

        # --- Yayıncı (publisher) ---
        # Kaplumbağaya hız komutu göndermek için. 10 = kuyruk boyutu
        # (mesajlar birikirse en fazla 10 tanesi bekletilir).
        self.cmd_pub = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)

        # --- Aboneler (subscriber) ---
        # /asama_no'ya mesaj gelince asama_geldi() fonksiyonu çağrılır.
        self.create_subscription(Int32, '/asama_no', self.asama_geldi, 10)
        # turtlesim konumu sürekli yayınlar; her gelişte pose_geldi() çağrılır.
        self.create_subscription(Pose, '/turtle1/pose', self.pose_geldi, 10)

        # --- Zamanlayıcı (timer) ---
        # Her 0.05 saniyede bir (saniyede 20 kez) dongu() çalışır.
        self.create_timer(0.05, self.dongu)

        # --- Ayarlar (atölyede değiştirmesi kolay olsun diye hepsi burada) ---
        self.KENAR = 2.0                       # karenin kenar uzunluğu (turtlesim birimi)
        self.HIZ = 1.0                         # ileri gitme hızı (birim/saniye)
        self.DONUS_HIZI = 0.8                  # kare köşelerinde dönüş hızı (radyan/saniye)
        self.DAIRE_ACISAL_HIZ = 0.5            # daire için dönüş hızı; yarıçap = HIZ / DAIRE_ACISAL_HIZ = 2
        self.HEDEF_X, self.HEDEF_Y = 8.0, 8.0  # 3. aşamada gidilecek nokta (ekran 0..11 arası)

        # --- Durum değişkenleri (node'un "hafızası") ---
        self.pose = None          # kaplumbağanın son konumu (henüz gelmediyse None)
        self.asama = 0            # şu an aktif olan aşama numarası
        self.calisiyor = False    # bir görev (kare/daire/hedef) sürüyor mu?
        self.yeni_asama = False   # yeni aşama geldi mi? (başlangıç değerleri ayarlanmalı mı?)

        # Kare için gereken değişkenler
        self.kare_mod = 'ileri'   # karede iki mod var: 'ileri' (kenar çiz) veya 'don' (köşede dön)
        self.kenar_sayisi = 0     # kaç kenar tamamlandı (4 olunca kare biter)
        self.ref_x = self.ref_y = self.ref_theta = 0.0  # kenarın/dönüşün başladığı konum ve açı

        # Daire için gereken değişkenler
        self.toplam_aci = 0.0     # şimdiye kadar toplam ne kadar dönüldü (2*pi = 360° olunca biter)
        self.onceki_theta = 0.0   # bir önceki adımdaki açı (fark hesaplamak için)

        # Terminale bilgi mesajı yaz
        self.get_logger().info('Aşama yöneticisi hazır, /asama_no bekleniyor.')

    # ------------------------------------------------------------------
    # CALLBACK'LER: sadece gelen veriyi kaydeder, hareket ettirmez
    # ------------------------------------------------------------------
    def pose_geldi(self, msg):
        """turtlesim'den konum geldikçe en son konumu sakla."""
        self.pose = msg

    def asama_geldi(self, msg):
        """/asama_no'dan yeni numara gelince çağrılır."""
        self.asama = msg.data  # Int32 mesajının içindeki sayı 'data' alanında

        if self.asama in (1, 2, 3):
            # Tanıdığımız bir aşama: görevi başlat
            self.calisiyor = True
            self.yeni_asama = True  # dongu() ilk adımda başlangıç değerlerini ayarlayacak
            self.get_logger().info(f'Aşama {self.asama} başlıyor.')
        else:
            # Tanımadığımız bir numara: görevi durdur, kaplumbağa yerinde bekler
            self.calisiyor = False
            self.get_logger().warn(f'Tanımsız aşama ({self.asama}), yerinde bekleniyor.')

    # ------------------------------------------------------------------
    # ANA DÖNGÜ (durum makinesi) - saniyede 20 kez çalışır
    # ------------------------------------------------------------------
    def dongu(self):
        # Henüz konum bilgisi gelmediyse hiçbir şey yapma
        if self.pose is None:
            return

        # Boş bir Twist mesajı: tüm hızlar 0 -> kaplumbağa durur.
        # Aşağıda bir görev çalışıyorsa bu mesaj değiştirilecek.
        cmd = Twist()

        if self.calisiyor:
            # Yeni bir aşama başladıysa, referans değerleri bir kez ayarla
            if self.yeni_asama:
                self.baslangici_ayarla()
                self.yeni_asama = False

            # Aktif aşamaya göre ilgili fonksiyondan hız komutunu al
            if self.asama == 1:
                cmd = self.kare()
            elif self.asama == 2:
                cmd = self.daire()
            elif self.asama == 3:
                cmd = self.hedefe_git()

        # Hesaplanan hız komutunu kaplumbağaya gönder
        self.cmd_pub.publish(cmd)

    def baslangici_ayarla(self):
        """Yeni aşamaya başlarken referans değerleri o anki konuma göre sıfırlar."""
        self.ref_x, self.ref_y = self.pose.x, self.pose.y  # başlangıç noktası
        self.ref_theta = self.pose.theta                   # başlangıç açısı
        self.kare_mod = 'ileri'                            # kare her zaman ileri giderek başlar
        self.kenar_sayisi = 0
        self.toplam_aci = 0.0
        self.onceki_theta = self.pose.theta

    def bitir(self, mesaj):
        """Görevi bitirir: bundan sonra dongu() sıfır hız yollar, kaplumbağa durur."""
        self.calisiyor = False
        self.get_logger().info(mesaj)

    # ------------------------------------------------------------------
    # AŞAMA 1: KARE  (ileri git -> 90° dön -> 4 kez tekrarla)
    # Süreye göre değil, KONUMA göre çalışır: "2 birim gittim mi?",
    # "90° döndüm mü?" diye kontrol eder. Bu yüzden daha güvenilirdir.
    # ------------------------------------------------------------------
    def kare(self):
        cmd = Twist()

        if self.kare_mod == 'ileri':
            # Kenarın başladığı noktadan şu ana kadar gidilen mesafe
            # (hypot = karekök(dx² + dy²), yani Pisagor)
            gidilen = math.hypot(self.pose.x - self.ref_x, self.pose.y - self.ref_y)

            if gidilen >= self.KENAR:
                # Kenar tamamlandı -> dönme moduna geç, dönüşün başladığı açıyı kaydet
                self.kare_mod = 'don'
                self.ref_theta = self.pose.theta
            else:
                # Henüz kenar bitmedi -> ileri git
                cmd.linear.x = self.HIZ

        else:  # self.kare_mod == 'don'
            # Dönüşün başından beri ne kadar dönüldü (mutlak değer)
            donulen = abs(aci_farki(self.pose.theta, self.ref_theta))

            if donulen >= math.pi / 2:  # pi/2 radyan = 90°
                # Köşe dönüldü -> bir kenar tamamlandı
                self.kenar_sayisi += 1
                if self.kenar_sayisi >= 4:
                    # 4 kenar bitti -> kare tamam
                    self.bitir('Kare tamamlandı.')
                else:
                    # Sıradaki kenara geç: yeni başlangıç noktasını kaydet
                    self.kare_mod = 'ileri'
                    self.ref_x, self.ref_y = self.pose.x, self.pose.y
            else:
                # Henüz 90° olmadı -> yerinde sola dön (pozitif açısal hız = sola)
                cmd.angular.z = self.DONUS_HIZI

        return cmd

    # ------------------------------------------------------------------
    # AŞAMA 2: DAİRE  (sabit ileri hız + sabit dönüş hızı = daire)
    # Toplam dönüş 360°'ye ulaşınca durur.
    # ------------------------------------------------------------------
    def daire(self):
        # Son adımdan bu yana dönülen açıyı toplama ekle
        self.toplam_aci += abs(aci_farki(self.pose.theta, self.onceki_theta))
        self.onceki_theta = self.pose.theta

        if self.toplam_aci >= 2 * math.pi:  # 2*pi radyan = 360°
            self.bitir('Daire tamamlandı.')
            return Twist()  # dur

        # Aynı anda hem ileri gidip hem dönünce kaplumbağa daire çizer
        cmd = Twist()
        cmd.linear.x = self.HIZ
        cmd.angular.z = self.DAIRE_ACISAL_HIZ
        return cmd

    # ------------------------------------------------------------------
    # AŞAMA 3: HEDEFE GİT  (oransal kontrol / P kontrolcü)
    # Önce hedefe doğru dön, yön doğruysa ilerle, yaklaştıkça yavaşla.
    # ------------------------------------------------------------------
    def hedefe_git(self):
        # Hedefe olan yatay ve dikey uzaklık
        dx = self.HEDEF_X - self.pose.x
        dy = self.HEDEF_Y - self.pose.y
        mesafe = math.hypot(dx, dy)  # hedefe düz çizgi mesafesi

        # Yeterince yaklaştıysak (0.1 birimden az) dur
        if mesafe < 0.1:
            self.bitir(f'Hedefe ulaşıldı: ({self.HEDEF_X}, {self.HEDEF_Y})')
            return Twist()

        # Hedefin hangi açıda olduğu (atan2 = dy/dx'in açısı, doğru çeyreği verir)
        hedef_aci = math.atan2(dy, dx)
        # Kaplumbağanın baktığı yön ile hedef yönü arasındaki fark
        aci_hatasi = aci_farki(hedef_aci, self.pose.theta)

        cmd = Twist()
        # Oransal kontrol: hata ne kadar büyükse o kadar hızlı dön (4.0 = kazanç)
        cmd.angular.z = 4.0 * aci_hatasi

        # Yaklaşık doğru yöne bakıyorsa (hata ~11°'den küçükse) ileri de git
        if abs(aci_hatasi) < 0.2:
            # Uzaktayken hızlı, yaklaştıkça yavaş git; ama en fazla 2.0 hızla
            cmd.linear.x = min(1.5 * mesafe, 2.0)

        return cmd


# ----------------------------------------------------------------------
# PROGRAMIN BAŞLANGIÇ NOKTASI
# 'ros2 run asama_paketi asama_yoneticisi' komutu bu main() fonksiyonunu çalıştırır
# (bu bağlantı setup.py içindeki entry_points satırında tanımlı).
# ----------------------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)       # ROS 2 iletişimini başlat
    node = AsamaYoneticisi()    # node'umuzu oluştur
    try:
        # spin = node'u canlı tut: gelen mesajları dinle, timer'ı çalıştır.
        # Program burada bekler, Ctrl+C'ye basılana kadar döner.
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl+C ile kapatılınca hata yazdırmadan sessizce çık
    finally:
        # Her durumda temizlik yap
        node.destroy_node()
        rclpy.try_shutdown()


# Dosya doğrudan 'python3 asama_yoneticisi.py' ile çalıştırılırsa da main() çalışsın
if __name__ == '__main__':
    main()
