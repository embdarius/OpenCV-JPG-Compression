// OpenCVApplication.cpp : Defines the entry point for the console application.
//

#include "stdafx.h"
#include "common.h"
#include <opencv2/core/utils/logger.hpp>
#include <vector>
#include <cmath>
#include <iostream>
#include <fstream>



const int Y_quantization_table[8][8] = {
        {16,11,10,16,24,40,51,61},
        {12,12,14,19,26,58,60,55},
        {14,13,16,24,40,57,69,56},
        {14,17,22,29,51,87,80,62},
        {18,22,37,56,68,109,103,77},
        {24,35,55,64,81,104,113,92},
        {49,64,78,87,103,121,120,101},
        {72,92,95,98,112,100,103,99}
};

const int C_quantization_table[8][8] = {
    {17,18,24,47,99,99,99,99},
    {18,21,26,66,99,99,99,99},
    {24,26,56,99,99,99,99,99},
    {47,66,99,99,99,99,99,99},
    {99,99,99,99,99,99,99,99},
    {99,99,99,99,99,99,99,99},
    {99,99,99,99,99,99,99,99},
    {99,99,99,99,99,99,99,99}
};

// Improved color space conversion with consistent channel ordering
// Primul pas: 
// Conversia in YCbCr ; Y = Luminanta(cat de inchis/deschis e pixelul) ; Cb = Chrominance-blue(diferenta dintre albastru si luminozitate)
// Cr = Chrominance-Red (diferenta dintre rosu si luminozitate) 

// Ochiul uman percepe mai bine Y, decat diferente de Cb, Cr => Comprimam mai tare Cb si Cr 
Mat_<Vec3b> rgb_to_ycbcr(Mat_<Vec3b> original_image) {
    Mat_<Vec3b> ycbcr_image(original_image.rows, original_image.cols);
    cvtColor(original_image, ycbcr_image, cv::COLOR_BGR2YCrCb);

    return ycbcr_image;
}


// Pas 2: implementeaza subsample 
//extrage dintr-o imagine de tip ycbcr, cele 3 componente : luminanta(Y), Cr si Cb - reduse in rezolutie
// pt fiecare bloc de 2x2 vom avea 1 pixel (factor 2) 
// 
// 4:2:0 
// Y => 4 valori (una pt fiecare pixel) 
// Cb si Cr => 1 valoare 

void downsample420(const Mat_<Vec3b>& ycbcr, Mat_<uchar>& Y, Mat_<uchar>& Cb_ds, Mat_<uchar>& Cr_ds) {
    int rows = ycbcr.rows;
    int cols = ycbcr.cols;

    //matricile de iesire 
    Y = Mat_<uchar>(rows, cols);           //componenta Y la rezolutie intreaga
    Cb_ds = Mat_<uchar>(rows / 2, cols / 2); //componenta Cb downsampled (jumatate pe fiecare dimensiune)
    Cr_ds = Mat_<uchar>(rows / 2, cols / 2); //componenta Cr downsampled

    // Extrage componenta Y (luminanta) fara modificari
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            Y(i, j) = ycbcr(i, j)[0];  // Y se afla pe canalul 0 in formatul OpenCV YCrCb
        }
    }

    // Subsampling 4:2:0 pentru Cr si Cb
    // Se face medierea blocurilor 2x2 pentru fiecare canal de crominanta
    for (int i = 0; i < rows; i += 2) {
        for (int j = 0; j < cols; j += 2) {
            int sum_cr = 0;
            int sum_cb = 0;

            // Parcurge fiecare pixel din blocul 2x2
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    int y_idx = min(i + dy, rows - 1);  // Pentru a nu depasi limitele imaginii
                    int x_idx = min(j + dx, cols - 1);

                    sum_cr += ycbcr(y_idx, x_idx)[1]; // Cr este pe canalul 1 in OpenCV
                    sum_cb += ycbcr(y_idx, x_idx)[2]; // Cb este pe canalul 2 in OpenCV
                }
            }

            // Se calculeaza media valorilor Cr si Cb in blocul 2x2
            Cr_ds(i / 2, j / 2) = sum_cr / 4;
            Cb_ds(i / 2, j / 2) = sum_cb / 4;
        }
    }
}


//imparte canalul grayscale intr-o lista de blocuri de 8x8 pixeli 
//pentru ca DCT se poate aplica doar pe blocuri de 8x8 


std::vector<Mat> split_into_blocks(const Mat_<uchar>& channel) {
    int rows = channel.rows;
    int cols = channel.cols;

    // Calculeaza dimensiunile cu padding, astfel incat sa fie multipli de 8
    //daca imaginea nu are dimensiuni multiple de 8, trebuie sa adaugam padding
    //pentru a ajunge la multiplu de 8 (ex 513 : 519 nu e o dimensiune valida => trebuie padding) 
    int padded_rows;
    if (rows % 8 == 0) {
        padded_rows = rows;
    }
    else {
        padded_rows = rows + (8 - rows % 8);
    }

    int padded_cols;
    if (cols % 8 == 0) {
        padded_cols = cols;
    }
    else {
        padded_cols = cols + (8 - cols % 8);
    }

    // creeaza o matrice noua cu padding folosind replicarea marginilor
    Mat padded;
    //folosim functia pentru a adauga padding (replicand marginile) 
    // BORDER_REPLICATE => ultimul rand/col e replicat pana se ajunge la dimensiunea dorita 
    copyMakeBorder(channel, padded, 0, padded_rows - rows, 0, padded_cols - cols, BORDER_REPLICATE);

    std::vector<Mat> blocks;

    // Extrage blocuri 8x8 din matricea cu padding
    for (int i = 0; i < padded_rows; i += 8) {
        for (int j = 0; j < padded_cols; j += 8) {
            // Taie un bloc 8x8 si il copiaza pentru a-l stoca separat
            blocks.push_back(padded(Rect(j, i, 8, 8)).clone());
        }
    }

    return blocks;
}




#define N 8
// mai inceata decat CV::DCT 

void custom_dct(const Mat& input, Mat& output) {
    float input_array[N][N], output_array[N][N];

    //copiere din Mat în array 2D
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            input_array[i][j] = input.at<float>(i, j);

    // Aplicare DCT
    for (int u = 0; u < N; ++u) {
        for (int v = 0; v < N; ++v) {
            float sum = 0.0f;

            for (int x = 0; x < N; ++x) {
                for (int y = 0; y < N; ++y) {
                    sum += input_array[x][y] *
                        cos((2 * x + 1) * u * PI / (2.0 * N)) *
                        cos((2 * y + 1) * v * PI / (2.0 * N));
                }
            }

            float cu, cv;
            if (u == 0)
                cu = sqrt(1.0f / N);
            else
                cu = sqrt(2.0f / N);

            if (v == 0)
                cv = sqrt(1.0f / N);
            else
                cv = sqrt(2.0f / N);

            output_array[u][v] = cu * cv * sum;
        }
    }

    //copiere din array 2D în Mat
    output = Mat(N, N, CV_32F);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            output.at<float>(i, j) = output_array[i][j];
}

void custom_idct(const Mat& input, Mat& output)
{
    float input_array[N][N];
    float result_array[N][N];

    //converteste matrice -> array 
    for (int row = 0; row < N; ++row)
    {
        for (int col = 0; col < N; ++col)
        {
            input_array[row][col] = input.at<float>(row, col);
        }
    }

    //IDCT 2D
    for (int x = 0; x < N; ++x)
    {
        for (int y = 0; y < N; ++y)
        {
            float sum = 0.0f;

            for (int u = 0; u < N; ++u)
            {
                float cu;
                if (u == 0)
                {
                    cu = sqrt(1.0f / N);
                }
                else
                {
                    cu = sqrt(2.0f / N);
                }

                for (int v = 0; v < N; ++v)
                {
                    float cv;
                    if (v == 0)
                    {
                        cv = sqrt(1.0f / N);
                    }
                    else
                    {
                        cv = sqrt(2.0f / N);
                    }

                    float coefficient = input_array[u][v];
                    float basis_x = cos((2 * x + 1) * u * CV_PI / (2.0f * N));
                    float basis_y = cos((2 * y + 1) * v * PI / (2.0f * N));

                    sum += cu * cv * coefficient * basis_x * basis_y;
                }
            }

            result_array[x][y] = sum;
        }
    }

    //conversie array -> matrice (Mat) 
    output = Mat(N, N, CV_32F);
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            output.at<float>(i, j) = result_array[i][j];
        }
    }
}


//aplicam DCT pe fiecare bloc de 8x8 
//transforma fiecare bloc de 8x8 de valori ale pixelilor din spatiul imaginii in spatiul frecventei
// => cele mai importante informatii vizuale sunt concentrate in mai putine valori 
std::vector<Mat> compute_dct_blocks(const std::vector<Mat>& blocks) {
    std::vector<Mat> dct_blocks;

    for (const Mat& block : blocks) {
        Mat float_block, shifted_block, dct_block;

        //convertesc blocul la float pentru a putea aplica DCT
        block.convertTo(float_block, CV_32F);

        //scadem 128 pentru a centra valorile in jurul lui 0 (interval [-128, 127])
        shifted_block = float_block - 128.0f;

        //aplicam transformata discreta cosinus (DCT) pe blocul shiftat
        custom_dct(shifted_block, dct_block);
        //dct(shifted_block, dct_block); 

        //adaugam blocul DCT rezultat in vectorul de output
        dct_blocks.push_back(dct_block);
    }

    return dct_blocks;
}


// prin cuantizare, se reduce precizia valorilor DCT 
// face posibila compresia ulterioara (RLE) 
// va rezulta o compresie lossy ( cu pierdere de calitate) 
Mat quantize_dct_block(const Mat& dct_block, const int quantization_table[8][8]) {
    Mat quantized_block = dct_block.clone();

    // Parcurgem fiecare element din blocul DCT de 8x8
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            // Impartim valoarea DCT la valoarea din tabelul de cuantizare
            // si rotunjim rezultatul
            quantized_block.at<float>(i, j) = round(dct_block.at<float>(i, j) / quantization_table[i][j]);
        }
    }

    // Returnam blocul cuantizat
    return quantized_block;
}


std::vector<Mat> quantize_dct_blocks(const std::vector<Mat>& dct_blocks, const int quantization_table[8][8]) {
    std::vector<Mat> quantized_blocks;

    // Parcurgem toate blocurile DCT calculate
    for (const Mat& block : dct_blocks) {
        // Cuantizam fiecare bloc folosind functia definita anterior
        Mat quantized_block = quantize_dct_block(block, quantization_table);

        // Adaugam blocul cuantizat in vectorul rezultat
        quantized_blocks.push_back(quantized_block);
    }

    // Returnam vectorul cu toate blocurile cuantizate
    return quantized_blocks;
}


// transforma un bloc de 8x8 intr-un vector de 64 inturi, aranjati in zig-zag 
// pune coeficientii de frecventa mica ( mai importanti ) la inceput
// grupeaza frecvente inalte ( de obicei 0 ) la final => Compresie eficienta prin RLE (in pasii urmatori) 
std::vector<int> zigzag_scan(const Mat& block) {
    std::vector<int> zigzag(64);

    // Modelul corect de zigzag pentru un bloc 8x8
    int zigzag_order[64] = {
        0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    };

    // Parcurgem blocul 8x8 si extragem valorile in ordinea zigzag
    // de mentionat ca se converteste de la float la int in vectorul final, pentru ca valorile trebuie sa fie int dupa cuantizare 
    for (int i = 0; i < 64; i++) {
        int row = zigzag_order[i] / 8;
        int col = zigzag_order[i] % 8;
        zigzag[i] = static_cast<int>(block.at<float>(row, col));
    }

    return zigzag;
}


// apeleaza scanarea zig-zag pentru fiecare block quantizat in pasii anteriori 
// si salvam rezultatul intr-un vector de (vectori de 64 coeficienti reordonati corespunzator in conformitate cu ordinea zig-zag)
std::vector<std::vector<int>> zigzag_scan_blocks(const std::vector<Mat>& quantized_blocks) {
    std::vector<std::vector<int>> zigzag_blocks;

    // Parcurgem toate blocurile cuantizate si aplicam zigzag scan pe fiecare
    for (const Mat& block : quantized_blocks) {
        std::vector<int> zigzag = zigzag_scan(block);
        zigzag_blocks.push_back(zigzag);
    }

    return zigzag_blocks;
}


// optimizeaza codarea pentru secventele de zerouri, care apar des dupa cuantizare
std::vector<std::pair<int, int>> run_length_encode(const std::vector<int>& data) {
    std::vector<std::pair<int, int>> encoded_data;

    int zero_count = 0;

    //parcurgem toate valorile din vector
    for (size_t i = 0; i < data.size(); ++i) {
        if (data[i] == 0) {
            zero_count++; //numaram zerourile consecutive
        }
        else {
            // cand gasim o valoare nenula, salvam numarul de zerouri si valoarea nenula
            encoded_data.push_back({ zero_count, data[i] });
            zero_count = 0; 
        }
    }

    // daca vectorul se termina cu zerouri, le salvam aici
    if (zero_count > 0) {
        encoded_data.push_back({ zero_count, 0 });
    }

    return encoded_data;
}

// Salvare date comprimate RLE cu header pentru dimensiuni si info blocuri
void save_compressed_data_rle(
    const std::vector<std::vector<int>>& Y_zigzag,
    const std::vector<std::vector<int>>& Cb_zigzag,
    const std::vector<std::vector<int>>& Cr_zigzag,
    int original_width,
    int original_height,
    const std::string& filename) {

    std::ofstream outFile(filename, std::ios::binary);

    if (!outFile) {
        std::cout << "Eroare fisier output"; 
        return;
    }

    // scriem header: latimea si inaltimea originala a imaginii input 
    outFile.write(reinterpret_cast<const char*>(&original_width), sizeof(int));
    outFile.write(reinterpret_cast<const char*>(&original_height), sizeof(int));

    // scriem numarul de blocuri pentru fiecare canal
    int y_blocks = Y_zigzag.size();
    int cb_blocks = Cb_zigzag.size();
    int cr_blocks = Cr_zigzag.size();

    outFile.write(reinterpret_cast<const char*>(&y_blocks), sizeof(int));
    outFile.write(reinterpret_cast<const char*>(&cb_blocks), sizeof(int));
    outFile.write(reinterpret_cast<const char*>(&cr_blocks), sizeof(int));

    // concatenam toate blocurile zigzag intr-un vector continuu per canal
    std::vector<int> y_data;
    for (const auto& block : Y_zigzag) {
        y_data.insert(y_data.end(), block.begin(), block.end());
    }

    std::vector<int> cb_data;
    for (const auto& block : Cb_zigzag) {
        cb_data.insert(cb_data.end(), block.begin(), block.end());
    }

    std::vector<int> cr_data;
    for (const auto& block : Cr_zigzag) {
        cr_data.insert(cr_data.end(), block.begin(), block.end());
    }

    // aplicam RLE pentru fiecare canal separat => Compresie a datelor 
    auto y_rle = run_length_encode(y_data);
    auto cb_rle = run_length_encode(cb_data);
    auto cr_rle = run_length_encode(cr_data);

    //dimensiunile datelor RLE pentru fiecare canal
    int y_rle_size = y_rle.size();
    int cb_rle_size = cb_rle.size();
    int cr_rle_size = cr_rle.size();

    outFile.write(reinterpret_cast<const char*>(&y_rle_size), sizeof(int));
    outFile.write(reinterpret_cast<const char*>(&cb_rle_size), sizeof(int));
    outFile.write(reinterpret_cast<const char*>(&cr_rle_size), sizeof(int));

    // scriem datele RLE pentru canalul Y
    for (const auto& pair : y_rle) {
        outFile.write(reinterpret_cast<const char*>(&pair.first), sizeof(int));
        outFile.write(reinterpret_cast<const char*>(&pair.second), sizeof(int));
    }

    // scriem datele RLE pentru canalul Cb
    for (const auto& pair : cb_rle) {
        outFile.write(reinterpret_cast<const char*>(&pair.first), sizeof(int));
        outFile.write(reinterpret_cast<const char*>(&pair.second), sizeof(int));
    }

    // scriem datele RLE pentru canalul Cr
    for (const auto& pair : cr_rle) {
        outFile.write(reinterpret_cast<const char*>(&pair.first), sizeof(int));
        outFile.write(reinterpret_cast<const char*>(&pair.second), sizeof(int));
    }

    outFile.close();

    std::cout << "Compressed file saved to: " << filename << std::endl;
    std::cout << "Compression details: " << std::endl;
    std::cout << "  Input image size: " << original_width << "x" << original_height << std::endl;
}


// DECODING BACK TO IMAGE 

// Reconstruieste vectorul original din datele RLE
// primeste un vector de perechi : ex : (3,5) => [0,0,0,5] ... etc 
// adica 3 zero-uri inainte de o valoare diferita de 0 
std::vector<int> run_length_decode(const std::vector<std::pair<int, int>>& rle_data) {
    std::vector<int> decoded;

    for (const auto& pair : rle_data) {
        //adauga un sir de zerouri cu lungimea pair.first
        decoded.insert(decoded.end(), pair.first, 0);
        //daca nu e o secventa finala de zerouri, adauga si valoarea non-zero
        if (pair.second != 0 || pair.first == 0) {
            decoded.push_back(pair.second);
        }
    }
    return decoded;
}


// reconstruieste blocul 8x8 din vectorul de 64 elemente zigzag
// primeste vectorul de 64 valori intregi si reface matricea de 8x8 (float-uri) 
Mat inverse_zigzag_scan(const std::vector<int>& zigzag_data) {
    Mat block(8, 8, CV_32F);

    // Ordinea corecta zigzag pentru blocuri 8x8
    int zigzag_order[64] = {
        0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    };

    // adauga in blocul 8x8, conform ordinii zigzag inverse
    for (int i = 0; i < 64; i++) {
        int row = zigzag_order[i] / 8;
        int col = zigzag_order[i] % 8;
        block.at<float>(row, col) = zigzag_data[i];
    }

    return block;
}


// Functie care reface blocurile 8x8 din datele aplatizate (zigzag) 
// flat_data: vectorul cu toti coeficientii concatenati
// block_count: numarul de blocuri de refacut
std::vector<Mat> inverse_zigzag_blocks(const std::vector<int>& flat_data, int block_count) {
    std::vector<Mat> blocks;

    // Verificam daca avem suficiente date pentru toate blocurile
    if (flat_data.size() < static_cast<size_t>(block_count) * 64) {
        std::cout << "Eroare: date insuficiente pentru a reconstrui toate blocurile." << std::endl;
        return blocks;  // returnam vector gol
    }

    // pt fiecare bloc, extragem 64 de coeficienti si refacem blocul 8x8
    for (int b = 0; b < block_count; ++b) {
        std::vector<int> block_data(flat_data.begin() + b * 64,
            flat_data.begin() + (b + 1) * 64);
        Mat block = inverse_zigzag_scan(block_data);
        blocks.push_back(block);
    }

    return blocks;
}

// Functie pentru dequantizarea blocurilor DCT cuantizate
// quantized_blocks: vectorul de blocuri cuantizate (8x8)
// qtable: tabela de cuantizare (8x8)

// inmultim coeficientii DCT inapoi cu valorile din tabela de cuantizare pentru a reface coeficientii DCT cat mai aproape de original 
std::vector<Mat> dequantize_dct_blocks(const std::vector<Mat>& quantized_blocks, const int qtable[8][8]) {
    std::vector<Mat> dequantized_blocks;

    for (const Mat& qblock : quantized_blocks) {
        Mat deq = Mat(8, 8, CV_32F);

        // pt fiecare coeficient din bloc, inmultim cu valoarea din tabela de cuantizare
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                deq.at<float>(i, j) = qblock.at<float>(i, j) * qtable[i][j];
            }
        }
        dequantized_blocks.push_back(deq);
    }
    return dequantized_blocks;
}

// functie pentru calculul IDCT pe blocurile DCT
// dct_blocks: vector de blocuri DCT (float, 8x8)
// feturneaza vector de blocuri reconstruite (uint8, 8x8)
std::vector<Mat> inverse_dct_blocks(const std::vector<Mat>& dct_blocks) {
    std::vector<Mat> idct_blocks;

    for (const auto& dct : dct_blocks) {
        Mat result;

        // Aplicam transformata inversa DCT
        custom_idct(dct, result);

        // Adaugam offset-ul de 128 pentru revenirea la intervalul original
        result += 128.0f;

        //valorile sunt in intervalul valid [0, 255]
        for (int i = 0; i < result.rows; i++) {
            for (int j = 0; j < result.cols; j++) {
                float val = result.at<float>(i, j);
                result.at<float>(i, j) = max(0.0f, min(255.0f, val));
            }
        }

        // facem convertire la tipul 8-bit unsigned char pentru imagine
        Mat uint8_result;
        result.convertTo(uint8_result, CV_8U);

        idct_blocks.push_back(uint8_result);
    }

    return idct_blocks;
}

// functie care reconstruieste imaginea completa din blocuri 8x8
// blocks: vector de blocuri (8x8) tip CV_8U
// rows, cols: dimensiunile originale ale imaginii
// returneaza imaginea completa (CV_8U) cu dimensiunile originale
Mat merge_blocks(const std::vector<Mat>& blocks, int rows, int cols) {
    int blocks_per_row = (cols + 7) / 8; 
    Mat full_image(rows, cols, CV_8U, Scalar(0)); // imagine goala initial 

    int idx = 0; 
    for (int i = 0; i < (rows + 7) / 8; ++i) {
        for (int j = 0; j < blocks_per_row; ++j) {
            if (idx < blocks.size()) {


                // determinam dimensiunea efectiva pentru blocul de la margine (daca exista)
                int dest_width = min(8, cols - j * 8);
                int dest_height = min(8, rows - i * 8);

                // rect unghiular sursa si destinatie
                Rect src_rect(0, 0, dest_width, dest_height);
                Rect dest_rect(j * 8, i * 8, dest_width, dest_height);

                //copiem portiunea blocului in imaginea finala
                blocks[idx++](src_rect).copyTo(full_image(dest_rect));
            }
        }
    }

    return full_image;
}


void load_and_reconstruct(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cout << "Eroare deschidere fisier (load_and_reconstruct)" << filename << std::endl;
        return;
    }

    //citim header-ul din fisierul comprimat 
    int original_width, original_height;
    int y_blocks, cb_blocks, cr_blocks;
    int y_rle_size, cb_rle_size, cr_rle_size;

    file.read(reinterpret_cast<char*>(&original_width), sizeof(int));
    file.read(reinterpret_cast<char*>(&original_height), sizeof(int));
    file.read(reinterpret_cast<char*>(&y_blocks), sizeof(int));
    file.read(reinterpret_cast<char*>(&cb_blocks), sizeof(int));
    file.read(reinterpret_cast<char*>(&cr_blocks), sizeof(int));
    file.read(reinterpret_cast<char*>(&y_rle_size), sizeof(int));
    file.read(reinterpret_cast<char*>(&cb_rle_size), sizeof(int));
    file.read(reinterpret_cast<char*>(&cr_rle_size), sizeof(int));

    std::cout << "Citim fisier comprimat" << std::endl;

    // citeste RLE de pe channel Y 
    std::vector<std::pair<int, int>> y_rle;
    for (int i = 0; i < y_rle_size; i++) {
        int zero_run, value;
        file.read(reinterpret_cast<char*>(&zero_run), sizeof(int));
        file.read(reinterpret_cast<char*>(&value), sizeof(int));
        y_rle.emplace_back(zero_run, value);
    }

   // acelasi lucru pentru Cb 
    std::vector<std::pair<int, int>> cb_rle;
    for (int i = 0; i < cb_rle_size; i++) {
        int zero_run, value;
        file.read(reinterpret_cast<char*>(&zero_run), sizeof(int));
        file.read(reinterpret_cast<char*>(&value), sizeof(int));
        cb_rle.emplace_back(zero_run, value);
    }

    //acelasi lucru pentru Cr 
    std::vector<std::pair<int, int>> cr_rle;
    for (int i = 0; i < cr_rle_size; i++) {
        int zero_run, value;
        file.read(reinterpret_cast<char*>(&zero_run), sizeof(int));
        file.read(reinterpret_cast<char*>(&value), sizeof(int));
        cr_rle.emplace_back(zero_run, value);
    }

    //decodificam datele 
    // de pe canelele Y, Cb,Cr cu functia anterioara de decodificare 
    std::vector<int> y_data = run_length_decode(y_rle);
    std::vector<int> cb_data = run_length_decode(cb_rle);
    std::vector<int> cr_data = run_length_decode(cr_rle);


    // Verify data sizes match expected block counts
    if (y_data.size() != y_blocks * 64 || cb_data.size() != cb_blocks * 64 || cr_data.size() != cr_blocks * 64) {
        std::cout << "Diferenta dintre data size decodificata" << std::endl;
        return;
    }

    //converteste datele de tip zig-zag inapoi in blocuri 
    auto y_blocks_mat = inverse_zigzag_blocks(y_data, y_blocks);
    auto cb_blocks_mat = inverse_zigzag_blocks(cb_data, cb_blocks);
    auto cr_blocks_mat = inverse_zigzag_blocks(cr_data, cr_blocks);

    //decuantizare, inversam aplicarea DCT, si combinam blocurile 
    auto Y = merge_blocks(inverse_dct_blocks(dequantize_dct_blocks(y_blocks_mat, Y_quantization_table)),
        original_height, original_width);

    auto Cb = merge_blocks(inverse_dct_blocks(dequantize_dct_blocks(cb_blocks_mat, C_quantization_table)),
        original_height / 2, original_width / 2);

    auto Cr = merge_blocks(inverse_dct_blocks(dequantize_dct_blocks(cr_blocks_mat, C_quantization_table)),
        original_height / 2, original_width / 2);


    // facem operatia inversa a downsample-ului initial (facem upsample la Cb si Cr la dimensiunea originala) 
    Mat Cb_upsampled, Cr_upsampled;
    resize(Cb, Cb_upsampled, Size(original_width, original_height), 0, 0, INTER_LINEAR);
    resize(Cr, Cr_upsampled, Size(original_width, original_height), 0, 0, INTER_LINEAR);

    // combinam canalele Y, Cb,Cr => Imaginea de tip YCrCb 
    std::vector<Mat> ycrcb_channels = { Y, Cr_upsampled, Cb_upsampled }; 
    Mat ycrcb;
    merge(ycrcb_channels, ycrcb);

    //Convertim in RGB ( BGR in OpenCV ) pentru vizualizarea imaginii 
    Mat reconstructed;
    cvtColor(ycrcb, reconstructed, COLOR_YCrCb2BGR);

    imwrite("decompressed.bmp", reconstructed);
    std::cout << "Decompressed image saved" << std::endl;
}

int main()
{
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_FATAL);

    Mat_<Vec3b> img = imread("project-images/trandafiri.bmp");
    if (img.empty()) {
        std::cout << "Error loading input image" << std::endl;
        return -1;
    }
    std::cout << "Image loaded successfully. Size: " << img.cols << "x" << img.rows << std::endl;
    int original_cols = img.cols; 
    int original_rows = img.rows; 

    Mat_<Vec3b> converted = rgb_to_ycbcr(img);
    Mat_<uchar> Y, Cb_ds, Cr_ds;
    downsample420(converted, Y, Cb_ds, Cr_ds);

    std::cout << "YCbCr conversion and downsampling420 OK." << std::endl;

    std::vector<Mat> Y_blocks = split_into_blocks(Y);
    std::vector<Mat> Cb_blocks = split_into_blocks(Cb_ds);
    std::vector<Mat> Cr_blocks = split_into_blocks(Cr_ds);

    std::cout << "Split into blocks OK." << std::endl;

    std::vector<Mat> Y_dct = compute_dct_blocks(Y_blocks);
    std::vector<Mat> Cb_dct = compute_dct_blocks(Cb_blocks);
    std::vector<Mat> Cr_dct = compute_dct_blocks(Cr_blocks);

    std::cout << "DCT computation OK." << std::endl;


    std::vector<Mat> Y_quantized = quantize_dct_blocks(Y_dct, Y_quantization_table);
    std::vector<Mat> Cb_quantized = quantize_dct_blocks(Cb_dct, C_quantization_table);
    std::vector<Mat> Cr_quantized = quantize_dct_blocks(Cr_dct, C_quantization_table);

    std::cout << "Quantization OK." << std::endl;

    std::vector<std::vector<int>> Y_zigzag = zigzag_scan_blocks(Y_quantized);
    std::vector<std::vector<int>> Cb_zigzag = zigzag_scan_blocks(Cb_quantized);
    std::vector<std::vector<int>> Cr_zigzag = zigzag_scan_blocks(Cr_quantized);

    std::cout << "Zigzag scanning OK." << std::endl;

    save_compressed_data_rle(Y_zigzag, Cb_zigzag, Cr_zigzag,original_cols , original_rows, "compressed_data_rle.dariuspeg");


    // DECODING 
    load_and_reconstruct("compressed_data_rle.dariuspeg");
    

    return 0;
}